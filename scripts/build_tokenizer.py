"""Build V2C tokenizer from class-to-concept mappings."""

import argparse
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from v2c_cbm.tokenizer.v2c import V2CTokenizer
from v2c_cbm.utils.logging import setup_logger


def main():
    parser = argparse.ArgumentParser(description="Build V2C tokenizer")
    parser.add_argument("--json", required=True, help="Path to class-to-concepts JSON")
    parser.add_argument("--output", required=True, help="Output directory for artifacts")
    parser.add_argument("--encoder", default="clip", help="Text encoder type")
    parser.add_argument("--groups", help="Path to concept groups file")

    args = parser.parse_args()

    logger = setup_logger()
    logger.info("Building V2C tokenizer")

    # Create tokenizer
    tokenizer = V2CTokenizer()

    # Configure groups if provided
    groups_config = None
    if args.groups:
        groups_config = args.groups

    # Build from JSON
    artifacts = tokenizer.build_from_json(
        json_path=args.json,
        groups_config=groups_config
    )

    # Save artifacts
    tokenizer.save_artifacts(args.output)

    logger.info(f"Tokenizer artifacts saved to {args.output}")
    logger.info(f"Built vocabulary with {len(tokenizer.concepts_raw)} concepts")


if __name__ == "__main__":
    main()