from rgbt import GTOT
from rgbt.utils import RGBT_start, RGBT_end


def main():
    RGBT_start()

    try:
        gtot = GTOT()

        """
        GTOT 包含两个主要评估指标：
        1. MPR：Maximum Precision Rate
        2. MSR：Maximum Success Rate

        tracker_list 中每个元素的格式为：
        (
            tracker_name,
            result_path,
            bbox_type,
            prefix
        )

        bbox_type:
            "ltwh"   -> [left, top, width, height]
            "corner" -> 角点形式

        prefix:
            结果文件的文件名前缀。
            如果没有前缀，则设置为 ""。
        """

        tracker_list = [
            (
                "tracker3",
                "./RGBT_workspace/results/GTOT/rgbt3",
                "ltwh",
                "",
            ),
            
            (
                "tracker4",
                "./RGBT_workspace/results/GTOT/rgbt4",
                "ltwh",
                "",
            ),
            (
                "tracker5",
                "./RGBT_workspace/results/GTOT/rgbt5",
                "ltwh",
                "",
            ),
            (
                "tracker6",
                "./RGBT_workspace/results/GTOT/rgbt6",
                "ltwh",
                "",
            ),
            (
                "tracker7",
                "./RGBT_workspace/results/GTOT/rgbt7",
                "ltwh",
                "",
            ),
            (
                "tracker8",
                "./RGBT_workspace/results/GTOT/rgbt8",
                "ltwh",
                "",
            ),
            (
                "tracker9",
                "./RGBT_workspace/results/GTOT/rgbt9",
                "ltwh",
                "",
            ),
            (
                "tracker10",
                "./RGBT_workspace/results/GTOT/rgbt10",
                "ltwh",
                "",
            ),
            (
                "tracker11",
                "./RGBT_workspace/results/GTOT/rgbt11",
                "ltwh",
                "",
            ),
            (
                "tracker12",
                "./RGBT_workspace/results/GTOT/rgbt12",
                "ltwh",
                "",
            ),
            (
                "tracker14",
                "./RGBT_workspace/results/GTOT/rgbt14",
                "ltwh",
                "",
            ),
            (
                "tracker15",
                "./RGBT_workspace/results/GTOT/rgbt15",
                "ltwh",
                "",
            ),
            (
                "tracker16",
                "./RGBT_workspace/results/GTOT/rgbt16",
                "ltwh",
                "",
            ),
            (
                "tracker18",
                "./RGBT_workspace/results/GTOT/rgbt18",
                "ltwh",
                "",
            ),
            (
                "tracker19",
                "./RGBT_workspace/results/GTOT/rgbt19",
                "ltwh",
                "",
            ),
            (
                "tracker20",
                "./RGBT_workspace/results/GTOT/rgbt20",
                "ltwh",
                "",
            ),
        ]

        if not tracker_list:
            raise RuntimeError("tracker_list 为空，请至少注册一个 tracker。")

        tracker_names = [item[0] for item in tracker_list]

        if len(tracker_names) != len(set(tracker_names)):
            raise ValueError(
                "tracker_list 中存在重复的 tracker_name，"
                "每个 tracker 必须使用不同的名称。"
            )

        for tracker_name, result_path, bbox_type, prefix in tracker_list:
            gtot(
                tracker_name=tracker_name,
                result_path=result_path,
                bbox_type=bbox_type,
                prefix=prefix,
            )

        mpr_dict = gtot.MPR()

        msr_dict = {}

        for tracker_name, _, _, _ in tracker_list:
            msr_score, msr_detail = gtot.MSR(tracker_name)

            msr_dict[tracker_name] = {
                "score": msr_score,
                "detail": msr_detail,
            }

        print("=" * 80)
        print("GTOT Evaluation Results")
        print("=" * 80)

        for tracker_name, result_path, bbox_type, prefix in tracker_list:
            if tracker_name not in mpr_dict:
                raise KeyError(
                    f"MPR 结果中不存在 tracker：{tracker_name}。"
                    f"请检查结果路径和 tracker 注册是否正确。"
                )

            mpr_score = float(mpr_dict[tracker_name][0])
            msr_score = float(msr_dict[tracker_name]["score"])

            print(f"Tracker: {tracker_name}")
            print(f"Result path: {result_path}")
            print(f"BBox type: {bbox_type}")
            print(f"Prefix: {prefix}")
            print(f"MPR: {mpr_score:.4f}")
            print(f"MSR: {msr_score:.4f}")
            print("-" * 80)

        save_txt = "evaluation_results_gtot.txt"

        with open(save_txt, "w", encoding="utf-8") as f:
            f.write("GTOT Evaluation Results\n")
            f.write("=" * 80 + "\n\n")

            for tracker_name, result_path, bbox_type, prefix in tracker_list:
                mpr_score = float(mpr_dict[tracker_name][0])
                msr_score = float(msr_dict[tracker_name]["score"])

                f.write(f"{tracker_name}:\n")
                f.write(f"Result path: {result_path}\n")
                f.write(f"BBox type: {bbox_type}\n")
                f.write(f"Prefix: {prefix}\n")
                f.write(f"MPR: {mpr_score:.4f}\n")
                f.write(f"MSR: {msr_score:.4f}\n")
                f.write("\n")

        print(f"Evaluation results have been saved to: {save_txt}")

        gtot.draw_plot(metric_fun=gtot.MPR)
        gtot.draw_plot(metric_fun=gtot.MSR)

    finally:
        RGBT_end()


if __name__ == "__main__":
    main()
