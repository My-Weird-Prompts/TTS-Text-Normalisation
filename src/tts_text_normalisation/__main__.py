"""CLI: read text from a file or stdin, write the normalised text to stdout.
    python -m tts_text_normalisation [FILE]   (residual digits/symbols are reported on stderr)"""
import sys
from . import normalise, residual_tokens

def main() -> None:
    text = open(sys.argv[1]).read() if len(sys.argv) > 1 else sys.stdin.read()
    out = "\n".join(normalise(line) if line.strip() else line for line in text.splitlines())
    sys.stdout.write(out + "\n")
    left = residual_tokens(out)
    if left: print(f"residual tokens: {left}", file=sys.stderr)

if __name__ == "__main__":
    main()
