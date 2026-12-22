"""Refresh indexes only inside an explicitly selected, existing runtime session."""

import argparse

from interax_work.session import CodingSession


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", help="Existing agent workspace containing STATUS.md")
    args = parser.parse_args()
    session = CodingSession.open(args.project)
    session.refresh_index()
    print(f"Updated workspace indexes: {session.root}")


if __name__ == "__main__":
    main()
