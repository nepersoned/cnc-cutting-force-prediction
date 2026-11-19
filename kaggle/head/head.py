import glob
p = glob.glob("/kaggle/input/**/sampleSubmission.csv", recursive=True)[0]
with open(p, "rb") as f:
    for i in range(4): print(repr(f.readline()))
