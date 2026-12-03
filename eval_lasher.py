from rgbt import LasHeR

lasher = LasHeR()

"""
LasHeR have 3 benchmarks: PR, NPR, SR
"""


tracker_list = [
    ("tracker22", "RGBT_workspace/results/LasHeR/rgbt22"),
    ("tracker24", "RGBT_workspace/results/LasHeR/rgbt24"),
    ("tracker26", "RGBT_workspace/results/LasHeR/rgbt26"),
    ("tracker30", "RGBT_workspace/results/LasHeR/rgbt30"),

]




for tracker_name, result_path in tracker_list:
    lasher(tracker_name=tracker_name, result_path=result_path, bbox_type="ltwh")

pr_dict = lasher.PR()
npr_dict = lasher.NPR()
sr_dict = lasher.SR()

with open("evaluation_results.txt", "w") as f:
    for i, (tracker_name, _) in enumerate(tracker_list, start=10):
        f.write(f"{tracker_name}_{i}:\n")
        f.write(f"PR: {pr_dict[tracker_name][0]:.4f}\n")
        f.write(f"NPR: {npr_dict[tracker_name][0]:.4f}\n")
        f.write(f"SR: {sr_dict[tracker_name][0]:.4f}\n")
        f.write("\n")

print("Evaluation results have been saved to evaluation_results.txt")
