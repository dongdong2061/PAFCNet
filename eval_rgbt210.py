from rgbt import RGBT210

rgbt210 = RGBT210()

"""
RGBT210 commonly evaluates 2 benchmarks:
- PR
- SR

The result files should be in ltwh format.
"""

tracker_list = [

    ("tracker8", "./RGBT_workspace/results/RGBT210/rgbt8", "ltwh", ""),
    ("tracker10", "./RGBT_workspace/results/RGBT210/rgbt10", "ltwh", ""),
    ("tracker12", "./RGBT_workspace/results/RGBT210/rgbt12", "ltwh", ""),
    ("tracker14", "./RGBT_workspace/results/RGBT210/rgbt14", "ltwh", ""),
    ("tracker16", "./RGBT_workspace/results/RGBT210/rgbt16", "ltwh", ""),
    ("tracker18", "./RGBT_workspace/results/RGBT210/rgbt18", "ltwh", ""),
    ("tracker20", "./RGBT_workspace/results/RGBT210/rgbt20", "ltwh", ""),
    ("tracker22", "./RGBT_workspace/results/RGBT210/rgbt22", "ltwh", ""),   
    ("tracker24", "./RGBT_workspace/results/RGBT210/rgbt24", "ltwh", ""),
    ("tracker26", "./RGBT_workspace/results/RGBT210/rgbt26", "ltwh", ""),
    ("tracker28", "./RGBT_workspace/results/RGBT210/rgbt28", "ltwh", ""),
    ("tracker30", "./RGBT_workspace/results/RGBT210/rgbt30", "ltwh", ""),

]


for tracker_name, result_path, bbox_type, prefix in tracker_list:
    rgbt210(
        tracker_name=tracker_name,
        result_path=result_path,
        bbox_type=bbox_type,
        prefix=prefix,
    )


sr_dict = rgbt210.SR()
pr_dict = rgbt210.PR()


save_txt = "evaluation_results_rgbt210.txt"

with open(save_txt, "w", encoding="utf-8") as f:
    for tracker_name, result_path, bbox_type, prefix in tracker_list:
        sr = sr_dict[tracker_name][0]
        pr = pr_dict[tracker_name][0]

        f.write(f"{tracker_name}:\n")
        f.write(f"Result path: {result_path}\n")
        f.write(f"BBox type: {bbox_type}\n")
        f.write(f"Prefix: {prefix}\n")
        f.write(f"PR: {pr:.4f}\n")
        f.write(f"SR: {sr:.4f}\n")
        f.write("\n")

        print(f"{tracker_name}:")
        print(f"  PR: {pr:.4f}")
        print(f"  SR: {sr:.4f}")
        print()


print(f"Evaluation results have been saved to {save_txt}")


rgbt210.draw_plot(metric_fun=rgbt210.PR)
