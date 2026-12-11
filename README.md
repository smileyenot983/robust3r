# Robust3R

**Feed-Forward 3D Reconstruction from Unreliable Multimodal Data**

[Ramil Khafizov](https://openreview.net/profile?id=~Ramil_Khafizov1),
[Artem Komarichev](https://openreview.net/profile?id=~Artem_Komarichev2),
[Ruslan Rakhimov](https://rakhimovv.github.io/),
[Matvey Zaitsev](https://openreview.net/profile?id=~Matvey_Zaitsev1),
[Peter Wonka](https://peterwonka.net/),
[Evgeny Burnaev](https://scholar.google.com/citations?user=pCRdcOwAAAAJ)

**AAAI 2027** · [Paper](https://smileyenot983.github.io/robust3r/static/documents/robust3r_paper.pdf)
· [Project page](https://smileyenot983.github.io/robust3r/)
· [Weights](https://huggingface.co/smileyenot983/robust3r)

Robust3R reconstructs 3D scenes causally from RGB and optional depth, camera-pose,
and calibration priors. A depth encoder and recurrent scene state allow it to
continue reconstructing through missing RGB while handling unreliable geometry.

![Robust3R reconstructs a ScanNet office through an RGB outage, using available depth.](assets/robust3r-rgb-outage.webp)

*ScanNet office: RGB is withheld for views 11–30 while depth remains available.
Gray geometry has no observed RGB. See the project page for the full sequence.*

## Get started

Run commands from the repository root. Docker Compose uses
`docker compose -f docker/docker-compose.yaml`; see the Docker guide below.

- [Installation and usage](INSTALL.md)
- [Docker and Compose](docs/docker.md)
- [Inference](INSTALL.md#inference) and [bundled RGB/depth/camera examples](example_data/README.md)
- [Training and fine-tuning](docs/train.md)
- [Evaluation and benchmarking](docs/eval.md)
- [Dataset preparation](docs/preprocess.md)

The published checkpoint is `checkpoint_v64_bcore1.pth`, which produced the
paper's results. Inference, evaluation, and profiling default to image AFG +
TTT3R (`state_afg_img_ttt3r`).

## TODO

- [ ] Publish the complete data used for the benchmark on Hugging Face, including
  inputs, ground truth, exact splits/frame manifests, and dataset license notices.
- [ ] Verify that the current benchmark code runs the entire published suite
  end to end, and document the download commands and experiment configurations.

## Citation

If you use Robust3R in your research, please cite:

```bibtex
@inproceedings{khafizov2027robust3r,
  title = {{Robust3R}: Feed-Forward {3D} Reconstruction
           from Unreliable Multimodal Data},
  author = {Khafizov, Ramil and Komarichev, Artem and
            Rakhimov, Ruslan and Zaitsev, Matvey and
            Wonka, Peter and Burnaev, Evgeny},
  booktitle = {Proceedings of the AAAI Conference
               on Artificial Intelligence},
  year = {2027}
}
```

## Acknowledgements and license

Built on [CUT3R](https://github.com/CUT3R/CUT3R),
[DUSt3R](https://github.com/naver/dust3r), and [CroCo](https://github.com/naver/croco).
Code and published model weights are licensed under [CC BY-NC-SA 4.0](LICENSE).
Preserve the retained upstream [license](LICENSE_CUT3R) and
[CroCo notices](src/croco/NOTICE). Bundled 7Scenes examples retain their
[dataset license](example_data/LICENSE.rtf).
