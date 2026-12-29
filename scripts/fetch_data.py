"""Download the third-party input files at fixed versions and check their sha256. Nothing here is part of this repository.
DL_info.csv belongs to DeepLesion (official: https://nihcc.app.box.com/v/DeepLesion). The Box page cannot be scripted, so an identical public copy is used."""
import hashlib, urllib.request, urllib.parse, sys
from pathlib import Path
G="https://raw.githubusercontent.com/"; DLT=G+"JimmyCai91/DLT/ec886e8cb30a4e6a18860f1d1be2fbbdcfd53ae5/data/"; ST=G+"liaw05/STMixer/c465f7f8c84c0cd00e80b1647eb64d7639961522/data/"
F=[(DLT+"train.json","data/deeplesion_dlt/train.json","c322f3fc88205f8807fa5d13fd33f4b9ecbdaf7a6dc1a29bef6301406f0ce5bc"),
   (DLT+"valid.json","data/deeplesion_dlt/valid.json","e57b63906118c719794c6b35de8513fe6659159880c020f34572a9c410da76d9"),
   (DLT+"test.json","data/deeplesion_dlt/test.json","9940f66bc5199b1338cdf43aa92991467a5510ac558d7cf7bdc88c160a599bcb"),
   (G+"anir16293/Deep-Lesion/670c21e3eb4c65b0dab902db78b321249d69192e/DL_info.csv","data/raw/DL_info.csv","a8f57b4b1164c9ed770b5add2920d5f4c5f8defa0df467e12f6a51951e38995c"),
   (G+"rsummers11/CADLab/e6963e8dc58a3afce7f74f37021bda0ab8129fa4/LesaNet/program_data/text_mined_labels_171_and_split.json","data/raw/text_mined_labels_171_and_split.json","5aa1da620711df4a339f29cf71a66e7aed1fe516250cb1df8f596003dac14691")]
F+=[(ST+f,"data/raw/nlstt/"+f,h) for f,h in (("registration coordinates/data.csv","c1c44013444540307c610d17ab30db91346b56ef49c1d31185de1f77ca81365c"),("registration coordinates/growth_nodule_train0208.csv","77df0467052d25a15dbcbdeba3b38c53b1a63ee50a3159f86042125236892b02"),("registration coordinates/growth_nodule_val0208.csv","da45c53e44efc147ae34d1d51fc6c46d4ffea86a69725aa79048da4b05ad231e"),("registration coordinates/growth_nodule_test0208.csv","8311333ee74ff9700079ff09ee06af88d80b9ff20afa17686fa56239fea04df2"),("original coordinates/dataset_part_2301.csv","c32e020f928ee6c17e747eb03ea37b392ef5c3ae73728c7b9640a77594ee8708"))]
bad=0
for u,p,h in F:
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists(): urllib.request.urlretrieve(urllib.parse.quote(u,safe=":/"),p)
    ok=hashlib.sha256(p.read_bytes()).hexdigest()==h; bad+=not ok; print("ok " if ok else "BAD",p)
sys.exit(bad>0)
