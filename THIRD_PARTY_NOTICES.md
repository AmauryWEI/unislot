# Third-party notices

UniSlot is licensed under the PolyForm Noncommercial License 1.0.0 (see `LICENSE`). Parts of this
repository are adapted from the projects below. Those parts remain available under their original
licenses, reproduced or referenced here.

| Project | License | Copyright | Used in |
|---|---|---|---|
| [VideoSAUR](https://github.com/martius-lab/videosaur) | MIT | (c) 2023 Maximilian Seitzer and Andrii Zadaianchuk | Overall code structure (configuration, data pipeline, models, losses, metrics), VideoSAUR baseline |
| [SlotContrast](https://github.com/martius-lab/slotcontrast) | MIT | (c) 2023 Maximilian Seitzer and Andrii Zadaianchuk | SlotContrast baseline (contrastive slot loss) |
| [SRL](https://github.com/hynnsk/SRL) | MIT | (c) 2026 Hyun Seok Seong | SRL baseline losses (`unislot/losses.py`) and configurations |
| [SlotCurri](https://github.com/wjun0830/SlotCurri) | MIT (stated in its README; the repository has no LICENSE file) | the SlotCurri authors | Slot curriculum (`unislot/models.py`) and configurations |
| [SlotFormer](https://github.com/pairlab/SlotFormer) | MIT | (c) 2022 Ziyi Wu | Dynamics predictor (`unislot/modules/dynamics.py`), CLEVRER VQA (`vqa/`) |
| [nerv](https://github.com/Wuziyi616/nerv) | MIT | (c) 2022 Ziyi Wu | Transformer encoder builder (`vqa/model.py`) |
| [SAVi](https://github.com/google-research/slot-attention-video) | Apache-2.0 | Google LLC | ARI computation (`unislot/metrics.py`), SAVi baseline configuration |
| [timm](https://github.com/huggingface/pytorch-image-models) | Apache-2.0 | Ross Wightman | Attention / LayerScale blocks (`unislot/modules/networks.py`, `unislot/modules/utils.py`), ViT patch (`unislot/modules/timm.py`) |
| [torchvision](https://github.com/pytorch/vision) | BSD-3-Clause | (c) Soumith Chintala 2016, all contributors | Mask drawing (`unislot/visualizations.py`), mask boundaries (`unislot/metrics.py`) |
| [PyTorch](https://github.com/pytorch/pytorch) | BSD-3-Clause | (c) Facebook, Inc. and its affiliates | Multi-head attention (`unislot/modules/networks.py`) |
| [PyTorch Lightning](https://github.com/Lightning-AI/pytorch-lightning) | Apache-2.0 | The Lightning AI team | Worker seeding helper (`unislot/data/utils.py`) |

Depth Anything 3 is not included in this repository. It is installed separately with the optional
`depth` extra and is subject to its own license (and its model weights to their own terms).

## MIT License (VideoSAUR, SlotContrast)

Copyright (c) 2023 Maximilian Seitzer and Andrii Zadaianchuk

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## MIT License (SRL)

Copyright (c) 2026 Hyun Seok Seong

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## MIT License (SlotFormer, nerv)

Copyright (c) 2022 Ziyi Wu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Apache License 2.0 (SAVi, timm, PyTorch Lightning)

Full text: <https://www.apache.org/licenses/LICENSE-2.0>.

## BSD 3-Clause License (torchvision, PyTorch)

Full texts: <https://github.com/pytorch/vision/blob/main/LICENSE> and
<https://github.com/pytorch/pytorch/blob/main/LICENSE>.
