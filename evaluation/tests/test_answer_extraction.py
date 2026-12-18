import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_processing.answer_extraction import (
    extract_cmath_few_shot_test,
    extract_gsm_few_shot_cot_answer,
)


def test_gsm_thousands_separator():
    reasoning = 'So 500 + 500 = 1,000. The answer is 1,000.'
    assert extract_gsm_few_shot_cot_answer('', reasoning, 'cot') == '1000'


def test_gsm_trailing_period_and_negative():
    assert extract_gsm_few_shot_cot_answer('', 'The answer is 42.', 'cot') == '42'
    assert extract_gsm_few_shot_cot_answer('', 'The answer is -3.5.', 'cot') == '-3.5'


def test_gsm_invalid():
    assert extract_gsm_few_shot_cot_answer('', 'no number here', 'cot') == '[invalid]'


def test_cmath_thousands_separator():
    reasoning = '计算过程... 答案是 1,000。'
    assert extract_cmath_few_shot_test('', reasoning, 'cot') == '1000'
