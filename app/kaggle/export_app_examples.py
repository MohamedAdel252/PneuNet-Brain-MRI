# Export 60 test-set scans for the demo app (no training; takes a few seconds).
# Kaggle: New Notebook, Add Input "Brain Tumor MRI Dataset" (Masoud Nickparvar), paste this cell, Run.
# Then download /kaggle/working/app_examples.zip from the Output panel on the right.
import glob, os, zipfile

# 60 scans from the V2 test split (outputs/V2/split_test.csv), same tumor/no-tumor mix as the test set:
# 15 glioma, 12 meningioma, 17 pituitary, 16 no tumor. Chosen with random_state=42.
FILES = [
    "Testing/glioma/Te-gl_218.jpg",
    "Testing/glioma/Te-gl_204.jpg",
    "Training/pituitary/Tr-pi_810.jpg",
    "Training/notumor/Tr-no_329.jpg",
    "Training/glioma/Tr-gl_676.jpg",
    "Training/notumor/Tr-no_627.jpg",
    "Training/pituitary/Tr-pi_522.jpg",
    "Training/notumor/Tr-no_576.jpg",
    "Training/glioma/Tr-gl_1211.jpg",
    "Training/notumor/Tr-no_1096.jpg",
    "Testing/notumor/Te-no_206.jpg",
    "Training/notumor/Tr-no_1144.jpg",
    "Training/pituitary/Tr-pi_1100.jpg",
    "Training/glioma/Tr-gl_1284.jpg",
    "Testing/notumor/Te-no_222.jpg",
    "Training/meningioma/Tr-me_720.jpg",
    "Training/glioma/Tr-gl_41.jpg",
    "Testing/glioma/Te-gl_251.jpg",
    "Training/pituitary/Tr-pi_873.jpg",
    "Training/glioma/Tr-gl_695.jpg",
    "Testing/pituitary/Te-pi_180.jpg",
    "Training/meningioma/Tr-me_284.jpg",
    "Training/pituitary/Tr-pi_799.jpg",
    "Training/notumor/Tr-no_35.jpg",
    "Training/meningioma/Tr-me_626.jpg",
    "Training/notumor/Tr-no_652.jpg",
    "Training/meningioma/Tr-me_25.jpg",
    "Testing/pituitary/Te-pi_172.jpg",
    "Training/glioma/Tr-gl_467.jpg",
    "Training/pituitary/Tr-pi_1201.jpg",
    "Testing/meningioma/Te-me_198.jpg",
    "Testing/meningioma/Te-me_243.jpg",
    "Training/meningioma/Tr-me_339.jpg",
    "Testing/notumor/Te-no_200.jpg",
    "Training/glioma/Tr-gl_81.jpg",
    "Testing/pituitary/Te-pi_395.jpg",
    "Training/notumor/Tr-no_70.jpg",
    "Training/pituitary/Tr-pi_1003.jpg",
    "Training/pituitary/Tr-pi_1124.jpg",
    "Training/pituitary/Tr-pi_218.jpg",
    "Training/notumor/Tr-no_445.jpg",
    "Testing/glioma/Te-gl_46.jpg",
    "Training/meningioma/Tr-me_131.jpg",
    "Training/glioma/Tr-gl_767.jpg",
    "Training/notumor/Tr-no_1206.jpg",
    "Training/pituitary/Tr-pi_683.jpg",
    "Training/pituitary/Tr-pi_970.jpg",
    "Training/meningioma/Tr-me_209.jpg",
    "Training/notumor/Tr-no_904.jpg",
    "Training/glioma/Tr-gl_228.jpg",
    "Training/meningioma/Tr-me_908.jpg",
    "Training/meningioma/Tr-me_295.jpg",
    "Training/notumor/Tr-no_347.jpg",
    "Training/meningioma/Tr-me_1053.jpg",
    "Training/glioma/Tr-gl_1202.jpg",
    "Training/pituitary/Tr-pi_905.jpg",
    "Testing/glioma/Te-gl_59.jpg",
    "Testing/pituitary/Te-pi_137.jpg",
    "Training/notumor/Tr-no_1044.jpg",
    "Training/pituitary/Tr-pi_632.jpg"
]

roots = [r for r in glob.glob("/kaggle/input/**/", recursive=True)
         if os.path.isdir(os.path.join(r, "Training")) and os.path.isdir(os.path.join(r, "Testing"))]
assert roots, "Dataset not found: add the 'Brain Tumor MRI Dataset' by Masoud Nickparvar as Input"
root = roots[0]

missing = [f for f in FILES if not os.path.isfile(os.path.join(root, f))]
assert not missing, f"{len(missing)} files not found, e.g. {missing[:3]}"

with zipfile.ZipFile("/kaggle/working/app_examples.zip", "w") as z:
    for i, f in enumerate(FILES, 1):
        cls = f.split("/")[1]                                   # glioma / meningioma / pituitary / notumor
        label = "notumor" if cls == "notumor" else f"{cls}_tumor"
        z.write(os.path.join(root, f), arcname=f"{i:03d}_{label}_{os.path.basename(f)}")
print("Saved /kaggle/working/app_examples.zip with", len(FILES), "images")
