"""Generate the missing 64-rule refit evaluation using the original replay."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e1093'))
import evaluate_five

if __name__ == '__main__':
    draw = int(sys.argv[1])
    assert draw in evaluate_five.evaluation.DRAWS
    evaluate_five.OUT = evaluate_five.ROOT / 'e1105'
    evaluate_five.OUT.mkdir(exist_ok=True)
    evaluate_five.bank('dev_refit', draw)
