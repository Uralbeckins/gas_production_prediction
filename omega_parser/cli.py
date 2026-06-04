"""Command Line Interface for Omega Parser."""

import sys
from pathlib import Path
from typing import Literal, Optional

import click
import pandas as pd
import yaml

from .data import Timestamp
from .logger import get_logger
from .parsers import MainParser, RSMParser
from .parsers.settings import get_parser_config
from .utils.common import save_pkl

logger = get_logger("omega_parser.cli")


@click.group()
@click.option(
    "--verbose", "-v", count=True, help="Enable verbose logging (use -v, or -vv)"
)
@click.pass_context
def main(ctx: click.Context, verbose: int) -> None:
    """Omega Parser - Parse TNavigator simulation and RSM summary files.

    Args:
        ctx (click.Context):
            Click context object to store application state.
        verbose (int):
            Verbosity level for logging output.

    Returns:
        None:
            No return value.
    """
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose


@main.command()
@click.argument("file_path", type=click.Path(exists=False, path_type=Path))
@click.option(
    "--output",
    "-o",
    type=click.Path(path_type=Path),
    help="Output directory for parsed data",
)
@click.option(
    "--data-dir",
    "-d",
    type=click.Path(exists=True, path_type=Path),
    help="Data directory containing input files",
)
@click.pass_context
def parse(
    ctx: click.Context,
    file_path: Path,
    output: Optional[Path],
    data_dir: Optional[Path],
) -> None:
    """Parse TNavigator simulation files (.data, .inc).

    Args:
        ctx (click.Context):
            Click context object containing application state.
        file_path (Path):
            Path to the TNavigator simulation file to parse.
        output (Optional[Path]):
            Output directory for parsed data. If None, uses data_dir/parsed_output.
        data_dir (Optional[Path]):
            Data directory containing input files. If None, uses file_path parent.

    Returns:
        None:
            No return value.

    Raises:
        SystemExit:
            Exits with code 1 if parsing fails or no content is parsed.
    """
    verbose = ctx.obj["verbose"]

    # Determine data directory
    if data_dir is None:
        data_dir = file_path.parent

    # Create parser
    try:
        parser = MainParser(data_dir=data_dir, verbose=verbose)

        # Parse file
        click.echo(f"Parsing {file_path.name}...")
        timestamp = Timestamp()
        content = parser.read(rel_file_path=file_path, timestamp=timestamp)

        if content is None:
            click.echo("No content was parsed from the file.", err=True)
            sys.exit(1)

        # Save results
        if output:
            output_dir = output
        else:
            output_dir = data_dir.parent / "parsed_output"

        output_dir.mkdir(parents=True, exist_ok=True)
        # content.save(save_dir=output_dir, verbose=verbose > 0)
        # Save as pkl
        save_pkl(path=output_dir / "content.pkl", data=content)

        click.echo(f"✓ Parsed data saved to {output_dir}")
        click.echo(f"  Last timestamp: {timestamp.timestamp}")

        # Show summary
        sections = content.model_dump()
        non_empty_sections = [
            section
            for section, data in sections.items()
            if data and section != "undefined"
        ]

        if non_empty_sections:
            click.echo(f"  Sections with parsed data: {', '.join(non_empty_sections)}")

    except Exception as e:
        click.echo(f"Error parsing file: {e}", err=True)
        if verbose:
            import traceback

            traceback.print_exc()
        sys.exit(1)


@main.command("parse-rsm")
@click.argument("file_path", type=click.Path(exists=False, path_type=Path))
@click.option(
    "--output",
    "-o",
    type=click.Path(path_type=Path),
    help="Output file path (default: <filename>_parsed.parquet)",
)
@click.option(
    "--data-dir",
    "-d",
    type=click.Path(exists=True, path_type=Path),
    help="Data directory containing input files",
)
@click.pass_context
def parse_rsm(
    ctx: click.Context,
    file_path: Path,
    output: Optional[Path],
    data_dir: Optional[Path],
) -> None:
    """Parse RSM summary files (.rsm).

    Args:
        ctx (click.Context):
            Click context object containing application state.
        file_path (Path):
            Path to the RSM summary file to parse.
        output (Optional[Path]):
            Output file path for parsed data. If None, auto-generates with _parsed suffix.
        data_dir (Optional[Path]):
            Data directory containing input files. If None, uses file_path parent.

    Returns:
        None:
            No return value.

    Raises:
        SystemExit:
            Exits with code 1 if parsing fails or no data is parsed.
    """
    verbose = ctx.obj["verbose"]

    # Determine data directory
    if data_dir is None:
        data_dir = file_path.parent

    # Create parser
    try:
        parser = RSMParser(data_dir=data_dir, verbose=verbose)

        # Parse file
        click.echo(f"Parsing RSM file {file_path.name}...")
        df = parser.read(rel_file_path=file_path)

        if df is None or df.empty:
            click.echo("No data was parsed from the RSM file.", err=True)
            sys.exit(1)

        # Save results
        if output:
            output_path = output
        else:
            output_path = Path(data_dir, "parsed_output.parquet")

        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save as parquet (preserves MultiIndex columns)
        df.to_parquet(output_path)

        click.echo(f"✓ Parsed RSM data saved to {output_path}")
        click.echo(f"  DataFrame shape: {df.shape}")
        click.echo(f"  Time range: {df.index.min()} to {df.index.max()}")

        # Show column summary
        if isinstance(df.columns, pd.MultiIndex):
            fields = df.columns.get_level_values("field").unique()
            click.echo(
                f"  Fields: {', '.join(fields[:10])}"
                + (f" and {len(fields)-10} more" if len(fields) > 10 else "")
            )
        else:
            click.echo(f"  Columns: {len(df.columns)}")

    except Exception as e:
        click.echo(f"Error parsing RSM file: {e}", err=True)
        if verbose:
            import traceback

            traceback.print_exc()
        sys.exit(1)


@main.command("config-info")
@click.pass_context
def config_info(ctx: click.Context) -> None:
    """Show current configuration information.

    Args:
        ctx (click.Context):
            Click context object containing application state.

    Returns:
        None:
            No return value.

    Raises:
        SystemExit:
            Exits with code 1 if configuration loading fails.
    """

    try:
        # Get main parser configuration
        main_config = get_parser_config("MainParser")
        click.echo("Current configuration:")

        click.echo("\n=== Main Parser Configuration ===")
        click.echo(f"Extensions: {main_config.extensions}")
        click.echo(f"Parsers: {main_config.parsers}")
        click.echo(f"End keyword: {main_config.end_keyword}")
        click.echo("\n=== RSM Parser Configuration ===")
        try:
            rsm_config = get_parser_config("RSMParser")
            click.echo(f"Extensions: {rsm_config.extensions}")
        except:
            click.echo("RSM parser configuration not found")

        click.echo("\n=== Available Keyword Parsers ===")
        for parser_name in main_config.parsers:
            click.echo(f"  • {parser_name}")

    except Exception as e:
        click.echo(f"Error loading configuration: {e}", err=True)
        sys.exit(1)


@main.command("validate")
@click.argument("file_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--data-dir",
    "-d",
    type=click.Path(exists=True, path_type=Path),
    help="Data directory containing input files",
)
@click.pass_context
def validate(ctx: click.Context, file_path: Path, data_dir: Optional[Path]) -> None:
    """Validate file format and structure without full parsing.

    Args:
        ctx (click.Context):
            Click context object containing application state.
        file_path (Path):
            Path to the file to validate.
        data_dir (Optional[Path]):
            Data directory containing input files. If None, uses file_path parent.

    Returns:
        None:
            No return value.

    Raises:
        SystemExit:
            Exits with code 1 if validation fails.
    """
    verbose = ctx.obj["verbose"]

    # Determine data directory
    if data_dir is None:
        data_dir = file_path.parent

    try:
        # Check file extension
        if file_path.suffix.lower() in [".rsm"]:
            click.echo(f"✓ {file_path.name} is recognized as RSM summary file")
            parser_type = "RSM"
        elif file_path.suffix.lower() in [".data", ".inc"]:
            click.echo(
                f"✓ {file_path.name} is recognized as TNavigator simulation file"
            )
            parser_type = "Main"
        else:
            click.echo(
                f"⚠ {file_path.name} has unknown extension: {file_path.suffix}",
                err=True,
            )
            parser_type = "Unknown"

        # Basic file checks
        file_size = file_path.stat().st_size
        click.echo(f"  File size: {file_size:,} bytes ({file_size/1024/1024:.2f} MB)")

        # Try to read first few lines
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                lines = [f.readline().strip() for _ in range(5)]

            click.echo(f"  First lines preview:")
            for i, line in enumerate(lines[:3], 1):
                if line:
                    preview = line[:50] + "..." if len(line) > 50 else line
                    click.echo(f"    {i}: {preview}")

        except Exception as e:
            click.echo(f"  ⚠ Could not preview file content: {e}")

        if parser_type != "Unknown":
            click.echo(f"✓ File appears to be valid for {parser_type} parser")

    except Exception as e:
        click.echo(f"Error validating file: {e}", err=True)
        if verbose:
            import traceback

            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
