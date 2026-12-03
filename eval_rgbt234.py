from rgbt import RGBT234

rgbt234 = RGBT234()

"""
RGBT234 have 2 benchmarks:
MPR, MSR
"""

tracker_list = [
    ("tracker19", "RGBT_workspace/results/RGBT234/rgbt19"),
    ("tracker20", "RGBT_workspace/results/RGBT234/rgbt20"),
    ("tracker21", "RGBT_workspace/results/RGBT234/rgbt21"),
    ("tracker22", "RGBT_workspace/results/RGBT234/rgbt22"),
    ("tracker23", "RGBT_workspace/results/RGBT234/rgbt23"),
    ("tracker24", "RGBT_workspace/results/RGBT234/rgbt24"),
    ("tracker25", "RGBT_workspace/results/RGBT234/rgbt25"),
    ("tracker26", "RGBT_workspace/results/RGBT234/rgbt26"),
    ("tracker27", "RGBT_workspace/results/RGBT234/rgbt27"),
    ("tracker28", "RGBT_workspace/results/RGBT234/rgbt28"),
    ("tracker29", "RGBT_workspace/results/RGBT234/rgbt29"),
    ("tracker30", "RGBT_workspace/results/RGBT234/rgbt30"),

]

for tracker_name, result_path in tracker_list:
    rgbt234(
        tracker_name=tracker_name,
        result_path=result_path,
        bbox_type="ltwh"
    )

mpr_dict = rgbt234.MPR()
msr_dict = rgbt234.MSR()

with open("evaluation_rgbt234_results.txt", "w", encoding="utf-8") as f:
    for tracker_name, _ in tracker_list:
        f.write(f"{tracker_name}:\n")
        f.write(f"MPR: {mpr_dict[tracker_name][0]:.4f}\n")
        f.write(f"MSR: {msr_dict[tracker_name][0]:.4f}\n")
        f.write("\n")

print("Evaluation results have been saved to evaluation_rgbt234_results.txt")
