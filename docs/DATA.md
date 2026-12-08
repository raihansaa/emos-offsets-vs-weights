# Data

None of the data below is in this repository. Put each item at the path shown, relative to the repository root, where
the scripts look for it. The SHA-256 values are those of our copies, the ones the analyses read; where the amendment
log or a hash table recorded a value, ours still matches it.

## VoiceMOS Challenge 2026, Track 2

The organizers gave the training release and the evaluation release to the participating teams and later released
the evaluation labels [vmc2026; cooper2026]. The README of each release says that the data are provided
only for use in the challenge, may not be distributed outside a team and will later get a public distribution. We use
the training release for the 12,746 training utterances and the development partition, and the evaluation release for
the evaluation partition and the development labels.

| file | path | SHA-256 of our copy |
|---|---|---|
| training metadata | `vmc2026-track2/metadata.csv` | `b93a107b5ca53ab7920091212624350f18eb0d57caabd79f4e3d7e95d3dab8b2` |
| training ratings | `vmc2026-track2/sets/train.csv` | `ff6b737b3e7cee2f4f21feea1e6e71c1e6a1638c9b3ea79d26bbc6b52e0716a3` |
| development utterance list | `vmc2026-track2/sets/dev.scp` | `8e49984aeac9fa114ab16cd2b2c7427d53e3de4755f8f6993a8f96ff234b2cfc` |
| natural-speech lists, training release | `vmc2026-track2/ESD_utts_train_dev.csv`, `DT_utts_train_dev.csv` | `4dd9b647ea973b0d7847be96910783d2ba485d587068f6d4def5074764c41248`, `0361872e33f77d23bf20fc1e499373c9991a8d6a14ddb1938f4118d7b159795d` |
| evaluation metadata | `vmc2026_track2_eval_phase_distro/metadata.csv` | `ecdf1a83055d7807796770e5f7fddda53c233ba5b59edf6a039914cdd2f29af1` |
| development labels | `vmc2026_track2_eval_phase_distro/sets/dev_with_labels.csv` | `b184126e393147752074f65cfb39b18157e92499c3b459488980b69bf1308f0e` |
| natural-speech lists, evaluation release | `vmc2026_track2_eval_phase_distro/ESD_utts_eval.csv`, `DT_utts_eval.csv` | `56d023d525d5c17f4f553c8770f5d57a880b923175ecda2d6d3379f99d85361a`, `fb37b2bf47d22c164564161b8896c2666786ce220a83d1c4289a20338701fbc4` |
| evaluation labels | `eval_GT_labels.csv` | `d3a1bb9510197c54e3f790e48f17b7580229b86ea87057af4db1dadafd8435f1` |

The audio goes in `vmc2026-track2/wav/` and `vmc2026_track2_eval_phase_distro/wav/`. Neither release contains its
natural-speech audio, which comes from ESD (<https://github.com/HLTSingapore/Emotional-Speech-Data>, which requires a
license agreement) and DailyTalk (<https://github.com/keonlee9420/DailyTalk>). Follow the README of each release: put
`Emotional Speech Dataset (ESD).zip` and `dailytalk.zip` in the release folder, check the SoX and sv56 tools with the
training release's `00_get_dependencies.py`, and run the release's `01_prepare_external.py`, which selects those
utterances and normalizes their level.

The SHA-256 of the development labels file is written into `src/tds_a26.py` and `src/tds_a27.py`, and A28 takes it
from `tds_a26.py`. With another version of the file, every analysis that reads it refuses to score.

## RAVDESS

The Ryerson Audio-Visual Database of Emotional Speech and Song [ravdess] is distributed on Zenodo
(<https://doi.org/10.5281/zenodo.1188976>) under the CC BY-NC-SA 4.0 license.

| item | path | SHA-256 of our copy |
|---|---|---|
| speech audio, `Audio_Speech_Actors_01-24.zip`, unpacked | `external/ravdess/Actor_01/` to `Actor_24/` | |
| supporting-information file `pone.0196391.s004.xlsx` of [ravdess] | `external/ravdess/pone.0196391.s004.xlsx` | `15cf6f28117594918a64a728218d9da9cfdb41755f49648a8ca7644c99dfb8e9` |
| supporting-information file `pone.0196391.s008.xlsx` of [ravdess] | `external/ravdess_plos_s5/pone.0196391.s008.xlsx` | `b304b75a1a1a8928be557b0fe6a248c40db193e95e4d5b02073dce8dd034fcee` |

The outcome is computed from the per-rating responses in the second file, and the first is used to check that
computation against the corpus authors' published proportion correct.

## CREMA-D

The Crowd-sourced Emotional Multimodal Actors Dataset [cremad] is distributed at
<https://github.com/CheyneyComputerScience/CREMA-D> under the Open Database License, with its contents under the
Database Contents License. Its audio is stored with Git LFS, so clone the repository with Git LFS installed; its README
also names a mirror.

| item | path | SHA-256 of our copy |
|---|---|---|
| the repository, including `AudioWAV/` | `external/CREMA-D/` | |
| response table | `external/CREMA-D/finishedResponses.csv` | `939d02d2dddddf575bbccffb80f14f1d110fda88f092f2a68201994eb3bcb45b` |
| emotion-response table | `external/CREMA-D/finishedEmoResponses.csv` | `beaf937b1a802557fe499a54f236b12e5a2f82eea71f31208dc96ac5536cfbbd` |
| sentence codes | `external/CREMA-D/SentenceFilenames.csv` | `ba8c2d1ec4a0b585ca003ffe37fd59cff9a7e2d5b23389e4769b355fd363dfb7` |

## Encoders

Both encoders come from the Hugging Face Hub, which provides them as `pytorch_model.bin` only. `src/convert_wavlm.py`
downloads a repository and writes its weights as `model.safetensors`, with the configuration files, to
`work/models/<name>/`:

    python -X utf8 -I src/convert_wavlm.py
    python -X utf8 -I src/convert_wavlm.py --repo facebook/hubert-base-ls960

| encoder | Hub repository | `model.safetensors` | `config.json` |
|---|---|---|---|
| WavLM Base+ [wavlm] | `microsoft/wavlm-base-plus` | `1a252e49ddf1897f1f07f0d73c2a7cca86a05b0ad8d0189a6edc0ad3e55f1ae6` | `fea6df1c2700a3954fc07e70588aecc9055eeb28db2ff57151a2db0d19180ed4` |
| HuBERT Base [hubert] | `facebook/hubert-base-ls960` | `411e8e7f967ba2a68bc6fba072e6374effc390225c7fdb75b8731edd95717e15` | `56be398848bbd9cbc720172b0d45b2f01cac7652f2968f0f31f5faf9f2986acc` |

`outputs/tds/frozen_feats/wavlm_meta.json` and `hubert_meta.json` record the same weights and configurations, with the
SHA-256 of the features we extracted.

## Files the preparation steps write

These let you check each step of `docs/PIPELINE.md` against our run before the features are extracted.

| file | written by | SHA-256 of our copy |
|---|---|---|
| `work/utt_table.csv` | `src/prepare_data.py` | `a207823586ca9fb87024378f911ab8a62d8af65685d187f1a64790b555ecaa0b` |
| `work/wav16k_index.csv` | `src/cache_audio.py` | `feafa4c58b5b553547f778c7f37c788c1c553e6f8eb67caf0179b40b94b8234a` |
| `work/eval_table.csv` | `src/spl_prepare_eval.py` | `1ded0fbc39852a7c825da5fa4b4d0811115c385546e83a0bbf53e81be424401d` |
| `outputs/spl/probe_feats/train_rows.csv` | `src/make_rows.py` | `74bf3c8248a6db8650d7ecc24883e8aed54733d39eb67a4dff38117b52242c50` |
| `outputs/spl/probe_feats/eval_rows.csv` | `src/make_rows.py` | `f4f388fcaff2ad8cab9ff2279157924c32f2e3424c4d9c99cc7921c755cd6443` |

## References

- [vmc2026] W.-C. Huang, W. Wang, M. Sach, X. Gao, N. Sanders, E. Cooper and T. Toda, "The VoiceMOS Challenge 2026:
  Evaluating speech enhancement, emotional TTS and accented TTS systems," arXiv:2609.13792, 2026.
  <https://doi.org/10.48550/arXiv.2609.13792>
- [cooper2026] E. Cooper, X. Gao, T. Okamoto, T. Toda, N. Chen and H. Kawai, "A large-scale dataset of listener
  impressions of emotional TTS," in Proc. Interspeech, 2026, pp. 4265-4270.
  <https://www.isca-archive.org/interspeech_2026/cooper26_interspeech.html>
- [ravdess] S. R. Livingstone and F. A. Russo, "The Ryerson Audio-Visual Database of Emotional Speech and Song
  (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in North American English," PLOS ONE, vol. 13,
  no. 5, e0196391, 2018. <https://doi.org/10.1371/journal.pone.0196391>
- [cremad] H. Cao, D. G. Cooper, M. K. Keutmann, R. C. Gur, A. Nenkova and R. Verma, "CREMA-D: Crowd-sourced
  emotional multimodal actors dataset," IEEE Trans. Affect. Comput., vol. 5, no. 4, pp. 377-390, 2014.
  <https://doi.org/10.1109/TAFFC.2014.2336244>
- [wavlm] S. Chen et al., "WavLM: Large-scale self-supervised pre-training for full stack speech processing," IEEE J.
  Sel. Topics Signal Process., vol. 16, no. 6, pp. 1505-1518, 2022. <https://doi.org/10.1109/JSTSP.2022.3188113>
- [hubert] W.-N. Hsu, B. Bolte, Y.-H. H. Tsai, K. Lakhotia, R. Salakhutdinov and A. Mohamed, "HuBERT: Self-supervised
  speech representation learning by masked prediction of hidden units," IEEE/ACM Trans. Audio, Speech, Lang. Process.,
  vol. 29, pp. 3451-3460, 2021. <https://doi.org/10.1109/TASLP.2021.3122291>
