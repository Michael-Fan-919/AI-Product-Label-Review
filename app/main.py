"""Run OCR and compliance review for one product image."""

import argparse
import json

from app.graphs.main.workflow import ocr_graph


def main() -> None:
    parser = argparse.ArgumentParser(description="商品图片 OCR 与法规审核")
    parser.add_argument("--image", required=True, help="要审核的本地商品图片路径")
    parser.add_argument(
        "--crop", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
        help="可选裁剪框，使用原图像素坐标",
    )
    args = parser.parse_args()

    if args.image:
        result = ocr_graph.invoke(
            {"image_path": args.image, "crop_box": args.crop}
        )
        print(
            json.dumps(
                result["final_report"],
                ensure_ascii=False,
                indent=2,
            )
        )
        return


if __name__ == "__main__":
    main()
