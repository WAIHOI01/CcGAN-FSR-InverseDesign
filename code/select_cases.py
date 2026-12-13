"""Entry point: select parameter-gap cases for analysis."""
import argparse
from utils import DEFAULT_DATA_DIR
from analysis import select_param_gap_cases


def main():
    parser = argparse.ArgumentParser(description="Select high parameter-prediction-gap cases")
    parser.add_argument("--forward_arch", choices=["deeponet", "resnetmlp"], default="resnetmlp")
    parser.add_argument("--inverse_arch", choices=["mlp", "multibranch_resnet"], default="multibranch_resnet")
    parser.add_argument("--inverse_csv", type=str, default=None)
    parser.add_argument("--tandem_csv", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--top_params", type=int, default=3)
    parser.add_argument("--top_k", type=int, default=8)
    parser.add_argument("--inverse_output", choices=["sigmoid", "linear"], default="linear",
                        help="default 'linear' (filtered v3)")
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    opt = parser.parse_args()
    select_param_gap_cases(
        forward_arch=opt.forward_arch, inverse_arch=opt.inverse_arch,
        suffix="v3", inverse_output=opt.inverse_output,
        inverse_csv=opt.inverse_csv, tandem_csv=opt.tandem_csv,
        out_dir=opt.out_dir, top_params=opt.top_params, top_k=opt.top_k,
        data_dir=opt.data_dir,
    )


if __name__ == "__main__":
    main()
