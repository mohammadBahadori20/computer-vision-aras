"""Detect people in a still, a video or a mixed directory. No annotations required."""

from pipeline import parser, execute


def main(argv=None):
    p = parser(__doc__)
    return execute(p, p.parse_args(argv))


if __name__ == "__main__":
    main()
