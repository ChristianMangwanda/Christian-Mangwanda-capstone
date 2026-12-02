import sys, dataclasses, torch
from pathlib import Path
sys.path.insert(0, "/Users/christianmangwanda/Desktop/Capstone /resnet50")
import resnet_lib as R
c = R.ResNetConfig(weights=None)
m = R.build_resnet(c)
print("params", sum(p.numel() for p in m.parameters()), "out", tuple(m(torch.zeros(2,3,224,224)).shape))
f = R.build_resnet(dataclasses.replace(c, frozen_stages=3))
print("trainable with 3 frozen", sum(p.numel() for p in f.parameters() if p.requires_grad))
data = R.load_data(Path.home()/"capstone_data/baseline_cnn_fold1", fold=1)
for k in data:
    data[k] = R.SplitData(data[k].frame.iloc[:64].reset_index(drop=True), data[k].images[:64])
cfg = dataclasses.replace(c, max_epochs=2, batch_size=16, name="smoke")
m = R.train_resnet(cfg, 42, data, torch.device("cpu"), output_dir=Path(sys.argv[1]))
print({k: m[k] for k in ["test_macro_auc","best_epoch","epochs_trained","trainable_parameters"]})
