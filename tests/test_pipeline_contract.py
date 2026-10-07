from deadwoodai.cli import build_parser

def test_predict_cli_contract():
    args = build_parser().parse_args(["predict", "--input", "x.tif", "--output", "out"])
    assert args.cmd == "predict"
    assert args.device == "auto"
    assert args.no_analysis is False

def test_doctor_cli_contract():
    args = build_parser().parse_args(["doctor"])
    assert args.cmd == "doctor"
