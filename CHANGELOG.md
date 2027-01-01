# Changelog

## [0.19.0](https://github.com/liopeer/cv_lakehouse/compare/v0.18.1...v0.19.0) (2027-01-01)


### Features

* **train:** train at 16:10 and keep the labels in full precision ([#164](https://github.com/liopeer/cv_lakehouse/issues/164)) ([1bf1420](https://github.com/liopeer/cv_lakehouse/commit/1bf142058803753340a300194e2771ae8018acb0))
* **train:** train on cuda with a chosen image size and keep small boxes ([#162](https://github.com/liopeer/cv_lakehouse/issues/162)) ([8439b3d](https://github.com/liopeer/cv_lakehouse/commit/8439b3d71d451fa51dac2db4af0d6f8bd3bbd451))

## [0.18.1](https://github.com/liopeer/cv_lakehouse/compare/v0.18.0...v0.18.1) (2026-12-27)


### Bug Fixes

* **cv:** check the gold members in parts ([#159](https://github.com/liopeer/cv_lakehouse/issues/159)) ([0e82da9](https://github.com/liopeer/cv_lakehouse/commit/0e82da9bf208d25c198ef032aae4b947ecc35a06))

## [0.18.0](https://github.com/liopeer/cv_lakehouse/compare/v0.17.0...v0.18.0) (2026-12-27)


### Features

* **cv:** add objects365 ([#158](https://github.com/liopeer/cv_lakehouse/issues/158)) ([cd250aa](https://github.com/liopeer/cv_lakehouse/commit/cd250aac546efafe8bb4ae49849a2a0bc449c889))
* **train:** train an lt-detrv2-s baseline on an export release ([#151](https://github.com/liopeer/cv_lakehouse/issues/151)) ([c2609a3](https://github.com/liopeer/cv_lakehouse/commit/c2609a33ec0ea2c34c2ba5d5535565ea92de3083))


### Bug Fixes

* **train:** halt on a nan gradient and capture the batch ([#155](https://github.com/liopeer/cv_lakehouse/issues/155)) ([d0e5186](https://github.com/liopeer/cv_lakehouse/commit/d0e51863619680bbdc99659e0181e3a465d98f5d))
* **train:** leave out crowd images that overflow gpu memory ([#153](https://github.com/liopeer/cv_lakehouse/issues/153)) ([b8ca8e3](https://github.com/liopeer/cv_lakehouse/commit/b8ca8e35c68cf9c9229c686f4a0d16a76393ca60))
* **train:** leave out images above 100 boxes and take a batch size ([#154](https://github.com/liopeer/cv_lakehouse/issues/154)) ([2188b54](https://github.com/liopeer/cv_lakehouse/commit/2188b5409d00cdb60416a6d31b57d95e0085693a))
* **train:** restore batchnorm statistics on a skipped step and take a resume flag ([#157](https://github.com/liopeer/cv_lakehouse/issues/157)) ([3064f04](https://github.com/liopeer/cv_lakehouse/commit/3064f0416add10a702f411459b7a38439f0d5657))
* **train:** skip steps with a nan gradient and take a worker count ([#156](https://github.com/liopeer/cv_lakehouse/issues/156)) ([4b419f1](https://github.com/liopeer/cv_lakehouse/commit/4b419f1192cc225b25ccfeb011921a1f4612caeb))

## [0.17.0](https://github.com/liopeer/cv_lakehouse/compare/v0.16.0...v0.17.0) (2026-12-20)


### ⚠ BREAKING CHANGES

* mirror each layer in lightlystudio and review only exports ([#149](https://github.com/liopeer/cv_lakehouse/issues/149))
* **studio:** export event schema 2 with synsets, supersedes and reviews ([#137](https://github.com/liopeer/cv_lakehouse/issues/137))

### Features

* **cv:** add a work queue per gold group ([#139](https://github.com/liopeer/cv_lakehouse/issues/139)) ([31465ba](https://github.com/liopeer/cv_lakehouse/commit/31465baacce4ef2ba92f5e2003ed95d24492dab6))
* **cv:** fold the edits of export datasets into silver/curated ([#147](https://github.com/liopeer/cv_lakehouse/issues/147)) ([3ced1b8](https://github.com/liopeer/cv_lakehouse/commit/3ced1b8c475689182f40e474194ab67b1d073d6c))
* **cv:** serve studio exports from the gold api ([#144](https://github.com/liopeer/cv_lakehouse/issues/144)) ([f5dc9c0](https://github.com/liopeer/cv_lakehouse/commit/f5dc9c06302b8aac6c05f0681ac197dcb912d886))
* mirror each layer in lightlystudio and review only exports ([#149](https://github.com/liopeer/cv_lakehouse/issues/149)) ([6e50288](https://github.com/liopeer/cv_lakehouse/commit/6e50288fc378bac077a89ade958015e2094dc18b))
* **studio:** export event schema 2 with synsets, supersedes and reviews ([#137](https://github.com/liopeer/cv_lakehouse/issues/137)) ([6e7c197](https://github.com/liopeer/cv_lakehouse/commit/6e7c197c0979593002c44e7202a95165b7acd661))
* **studio:** tag images with their gold findings ([#150](https://github.com/liopeer/cv_lakehouse/issues/150)) ([0db7b3f](https://github.com/liopeer/cv_lakehouse/commit/0db7b3fd7e76da320766f74dcba063bc2c6a6830))


### Documentation

* describe curated edits and reviews ([#138](https://github.com/liopeer/cv_lakehouse/issues/138)) ([861d405](https://github.com/liopeer/cv_lakehouse/commit/861d4054e637340321b28a223dda4804963b0bde))

## [0.16.0](https://github.com/liopeer/cv_lakehouse/compare/v0.15.0...v0.16.0) (2026-12-19)


### ⚠ BREAKING CHANGES

* **cv:** merge silver/curated into every gold group ([#134](https://github.com/liopeer/cv_lakehouse/issues/134))

### Features

* **cv:** fetch the images of an export release ([#127](https://github.com/liopeer/cv_lakehouse/issues/127)) ([382dab8](https://github.com/liopeer/cv_lakehouse/commit/382dab83467eb55e4f07e1932b9de96cbbaa2f74))
* **cv:** merge silver/curated into every gold group ([#134](https://github.com/liopeer/cv_lakehouse/issues/134)) ([6a1f77f](https://github.com/liopeer/cv_lakehouse/commit/6a1f77fbcde85f2abad0576e6b04427ea70874df))
* **cv:** serve read-only silver views from the gold API ([#135](https://github.com/liopeer/cv_lakehouse/issues/135)) ([343d475](https://github.com/liopeer/cv_lakehouse/commit/343d475110d6ddf2d3a2ac68426ba38f3379e189))


### Performance

* **cv:** take silver image sizes from the media hashes ([#140](https://github.com/liopeer/cv_lakehouse/issues/140)) ([9553955](https://github.com/liopeer/cv_lakehouse/commit/955395533a12a9991d6a8daefc1482c9bd4b6683))

## [0.15.0](https://github.com/liopeer/cv_lakehouse/compare/v0.14.0...v0.15.0) (2026-12-19)


### ⚠ BREAKING CHANGES

* **studio:** sync one studio dataset per gold group ([#122](https://github.com/liopeer/cv_lakehouse/issues/122))
* **cv:** pin studio events per gold group as an outside input ([#121](https://github.com/liopeer/cv_lakehouse/issues/121))
* **cv:** serve and release the merged gold groups ([#120](https://github.com/liopeer/cv_lakehouse/issues/120))

### Features

* **cv:** build exports as coco json with lvis fields ([#125](https://github.com/liopeer/cv_lakehouse/issues/125)) ([ffbd8a9](https://github.com/liopeer/cv_lakehouse/commit/ffbd8a9b3ca3a562ae87f2c149c555aeafe8be9f))
* **cv:** build silver/curated from studio events ([#123](https://github.com/liopeer/cv_lakehouse/issues/123)) ([93f3a43](https://github.com/liopeer/cv_lakehouse/commit/93f3a436b6800a0ef257a0754f3ec09e25a83ec8))
* **cv:** check uplift with crop and class embeddings ([#129](https://github.com/liopeer/cv_lakehouse/issues/129)) ([b199379](https://github.com/liopeer/cv_lakehouse/commit/b19937951c63aae1a533219b090383d444068b03))
* **cv:** collapse gold boxes to the export targets ([#110](https://github.com/liopeer/cv_lakehouse/issues/110)) ([7122d7e](https://github.com/liopeer/cv_lakehouse/commit/7122d7e11328d235362645d51016471cbecf073e))
* **cv:** pin studio events per gold group as an outside input ([#121](https://github.com/liopeer/cv_lakehouse/issues/121)) ([5658293](https://github.com/liopeer/cv_lakehouse/commit/5658293f6463a8190be7b710bd7c05850c2c1c2d))
* **cv:** publish numbered export releases with a diff ([#126](https://github.com/liopeer/cv_lakehouse/issues/126)) ([32777b7](https://github.com/liopeer/cv_lakehouse/commit/32777b7bb7d91b2ee9796783c000d0d543c4eac0))
* **cv:** sample disjoint export splits by hash rank ([#111](https://github.com/liopeer/cv_lakehouse/issues/111)) ([be786d9](https://github.com/liopeer/cv_lakehouse/commit/be786d9fbf4896de518308912f59c575fc1a3cb2))
* **cv:** serve and release the merged gold groups ([#120](https://github.com/liopeer/cv_lakehouse/issues/120)) ([e9d27b7](https://github.com/liopeer/cv_lakehouse/commit/e9d27b74844920638f8b5dbff4254c1691178128))
* **studio:** sync one studio dataset per gold group ([#122](https://github.com/liopeer/cv_lakehouse/issues/122)) ([e46889a](https://github.com/liopeer/cv_lakehouse/commit/e46889a1d7166179c335bd4dd8989cb8a07f09d1))


### Bug Fixes

* **cv:** read only the header block of an image for its size ([#132](https://github.com/liopeer/cv_lakehouse/issues/132)) ([3c40ec3](https://github.com/liopeer/cv_lakehouse/commit/3c40ec39e69a53ffa33c36e80fcb78b9024e8ef6))

## [0.14.0](https://github.com/liopeer/cv_lakehouse/compare/v0.13.0...v0.14.0) (2026-12-19)


### ⚠ BREAKING CHANGES

* **cv:** remove the fold of curator edits from silver ([#119](https://github.com/liopeer/cv_lakehouse/issues/119))
* **cv:** read studio event files of schema version 2 ([#118](https://github.com/liopeer/cv_lakehouse/issues/118))

### Features

* **cv:** add the box matcher of the trust merge ([#106](https://github.com/liopeer/cv_lakehouse/issues/106)) ([45d16a7](https://github.com/liopeer/cv_lakehouse/commit/45d16a77792abecb5b003bf3924b0514382619a2))
* **cv:** add the export spec model ([#108](https://github.com/liopeer/cv_lakehouse/issues/108)) ([46c025d](https://github.com/liopeer/cv_lakehouse/commit/46c025d18d61f083cf12aa094b131f21239ec65e))
* **cv:** merge every annotation set per pixel group into gold ([#116](https://github.com/liopeer/cv_lakehouse/issues/116)) ([92c7572](https://github.com/liopeer/cv_lakehouse/commit/92c75729643100e3852ede7ec1bbe045d76c4739))
* **cv:** read studio event files of schema version 2 ([#118](https://github.com/liopeer/cv_lakehouse/issues/118)) ([7e74168](https://github.com/liopeer/cv_lakehouse/commit/7e7416838191d6a5f1dc8e08fa51a1c6d7bda62d))


### Bug Fixes

* **cv:** read the open images sizes concurrently ([#128](https://github.com/liopeer/cv_lakehouse/issues/128)) ([4708eff](https://github.com/liopeer/cv_lakehouse/commit/4708eff100126d342f9475e9c200085ae402a2a2))


### Refactoring

* **cv:** remove the fold of curator edits from silver ([#119](https://github.com/liopeer/cv_lakehouse/issues/119)) ([81f9b8f](https://github.com/liopeer/cv_lakehouse/commit/81f9b8fed5a36249bc6e1eaaf54c7c6e9a308ced))

## [0.13.0](https://github.com/liopeer/cv_lakehouse/compare/v0.12.0...v0.13.0) (2026-12-19)


### ⚠ BREAKING CHANGES

* **cv:** write synsets in silver and keep the target synsets in gold ([#104](https://github.com/liopeer/cv_lakehouse/issues/104))

### Features

* **cv:** add config/class_embeddings ([#113](https://github.com/liopeer/cv_lakehouse/issues/113)) ([3b4300c](https://github.com/liopeer/cv_lakehouse/commit/3b4300c475df8bcb424f453d3a1c6929baf91972))
* **cv:** add part_of edges for faces, heads and vehicles ([#117](https://github.com/liopeer/cv_lakehouse/issues/117)) ([15dc6e5](https://github.com/liopeer/cv_lakehouse/commit/15dc6e5f5ae62caca64de4bc234381572fea5567))
* **cv:** embed images and crops by their bytes ([#102](https://github.com/liopeer/cv_lakehouse/issues/102)) ([2c2cc6f](https://github.com/liopeer/cv_lakehouse/commit/2c2cc6f12c9a430d1d231d0bc6ea20f6d55add98))
* **cv:** embed text with the triton text encoder ([#112](https://github.com/liopeer/cv_lakehouse/issues/112)) ([22949b5](https://github.com/liopeer/cv_lakehouse/commit/22949b5de9fba1ca4d9296df217107d8f1b2c75c))
* **cv:** find near duplicate images across pixel groups ([#103](https://github.com/liopeer/cv_lakehouse/issues/103)) ([a0eee02](https://github.com/liopeer/cv_lakehouse/commit/a0eee029dfedee9524a9de13ce7372b8c812bd0a))
* **cv:** pin the deployment settings as config assets ([#105](https://github.com/liopeer/cv_lakehouse/issues/105)) ([357316c](https://github.com/liopeer/cv_lakehouse/commit/357316ccb2272e8e8a74771ab6186663225a1f54))
* **cv:** write synsets in silver and keep the target synsets in gold ([#104](https://github.com/liopeer/cv_lakehouse/issues/104)) ([242b588](https://github.com/liopeer/cv_lakehouse/commit/242b5881eb4bf74727e2a7686c2e65e5ceadf719))
* **cv:** write the coverage claims of each publisher in silver ([#107](https://github.com/liopeer/cv_lakehouse/issues/107)) ([f91eab1](https://github.com/liopeer/cv_lakehouse/commit/f91eab1e8beadbbbd8ba704a9e4b9c5e02156e8f))


### Bug Fixes

* **cv:** find the wordnet dict where its archive unpacks ([#115](https://github.com/liopeer/cv_lakehouse/issues/115)) ([abf1b4e](https://github.com/liopeer/cv_lakehouse/commit/abf1b4e5a9dccb2e47c16086e3e560d0fbc804ac))

## [0.12.0](https://github.com/liopeer/cv_lakehouse/compare/v0.11.0...v0.12.0) (2026-12-19)


### ⚠ BREAKING CHANGES

* move the class tables from the layer reference to the group config ([#95](https://github.com/liopeer/cv_lakehouse/issues/95))
* **studio:** upgrade lightly-studio to 1.5.0 and duckdb to 2 ([#87](https://github.com/liopeer/cv_lakehouse/issues/87))

### Features

* **cv:** add the class tree of the is_a edges ([#100](https://github.com/liopeer/cv_lakehouse/issues/100)) ([d77f768](https://github.com/liopeer/cv_lakehouse/commit/d77f768c1fc85d349b3c61049efd1e829bf09875))
* **cv:** add the class vocabulary as reference tables ([#90](https://github.com/liopeer/cv_lakehouse/issues/90)) ([b49ebff](https://github.com/liopeer/cv_lakehouse/commit/b49ebff830804addd7786864d16cb4e42478da72))
* **cv:** add the coverage rules as the asset config/coverage_rules ([#98](https://github.com/liopeer/cv_lakehouse/issues/98)) ([8007e8e](https://github.com/liopeer/cv_lakehouse/commit/8007e8e4cded01140247023522c892e3cf90667b))
* **cv:** add the media tables and the image sources ([#99](https://github.com/liopeer/cv_lakehouse/issues/99)) ([c78ab54](https://github.com/liopeer/cv_lakehouse/commit/c78ab5405b6890da38e1cdf3b1d822ec40091b64))
* **cv:** hash every image file with its size, dimensions and phash ([#101](https://github.com/liopeer/cv_lakehouse/issues/101)) ([8835724](https://github.com/liopeer/cv_lakehouse/commit/8835724d27471abb2f52c284c0fe41ec2e0a1df4))
* **cv:** key the classes by WordNet synsets and add every source class ([#91](https://github.com/liopeer/cv_lakehouse/issues/91)) ([cfdb0da](https://github.com/liopeer/cv_lakehouse/commit/cfdb0daa0d6e136ed729ffae76550d6b4cd4e806))


### Refactoring

* **cv:** move the vector cache out of the silver embeddings ([#97](https://github.com/liopeer/cv_lakehouse/issues/97)) ([0d26600](https://github.com/liopeer/cv_lakehouse/commit/0d26600fcd0ea90818cf94da79e72d150abd4014))
* move the class tables from the layer reference to the group config ([#95](https://github.com/liopeer/cv_lakehouse/issues/95)) ([0c26633](https://github.com/liopeer/cv_lakehouse/commit/0c2663348808c3e524ddb7eaa6b45b5fb15cbadb))


### Documentation

* **adr:** give each layer one job, pin every outside input, and record coverage ([#93](https://github.com/liopeer/cv_lakehouse/issues/93)) ([54dfbbd](https://github.com/liopeer/cv_lakehouse/commit/54dfbbd0ccaa067c29d87939069e4eef2126e78c))
* **adr:** key images by their bytes ([#94](https://github.com/liopeer/cv_lakehouse/issues/94)) ([497dd97](https://github.com/liopeer/cv_lakehouse/commit/497dd97158a0c118ed62f22dd5ba0fc1de774d4a))
* list casual conversations v2 and the aria gen 2 pilot dataset as candidates ([#92](https://github.com/liopeer/cv_lakehouse/issues/92)) ([8eb97d4](https://github.com/liopeer/cv_lakehouse/commit/8eb97d445bcae9d855af87a77d106f454bdcf69e))


### Build and dependencies

* **studio:** upgrade lightly-studio to 1.5.0 and duckdb to 2 ([#87](https://github.com/liopeer/cv_lakehouse/issues/87)) ([b8db24d](https://github.com/liopeer/cv_lakehouse/commit/b8db24d2749c799034198811f1454c471273424e))

## [0.11.0](https://github.com/liopeer/cv_lakehouse/compare/v0.10.0...v0.11.0) (2026-10-20)


### ⚠ BREAKING CHANGES

* **cv:** keep only the target classes in gold ([#86](https://github.com/liopeer/cv_lakehouse/issues/86))

### Features

* **cv:** keep only the target classes in gold ([#86](https://github.com/liopeer/cv_lakehouse/issues/86)) ([a061098](https://github.com/liopeer/cv_lakehouse/commit/a0610981950cf27145542df1ce2b87a8637bb96c))


### Bug Fixes

* apply the duckdb thread and memory limits in dagster runs ([#82](https://github.com/liopeer/cv_lakehouse/issues/82)) ([2358dac](https://github.com/liopeer/cv_lakehouse/commit/2358dace08ddfeb9bd119006fd435e11ecb95c53))
* **cv:** skip an eval release with the files of the last one ([#84](https://github.com/liopeer/cv_lakehouse/issues/84)) ([b6d2ceb](https://github.com/liopeer/cv_lakehouse/commit/b6d2cebf882ff43ec8a445a6226c2aded129d903))

## [0.10.0](https://github.com/liopeer/cv_lakehouse/compare/v0.9.0...v0.10.0) (2026-10-12)


### Features

* ship dagster-k8s, so a run on kubernetes is its own job ([#77](https://github.com/liopeer/cv_lakehouse/issues/77)) ([33c61a0](https://github.com/liopeer/cv_lakehouse/commit/33c61a0472d11f9596ec0bbbe9e14eb30f6f36e5))

## [0.9.0](https://github.com/liopeer/cv_lakehouse/compare/v0.8.0...v0.9.0) (2026-10-11)


### Features

* **cv:** show the embeddings in their own group in the dagster ui ([#75](https://github.com/liopeer/cv_lakehouse/issues/75)) ([744a1c2](https://github.com/liopeer/cv_lakehouse/commit/744a1c2b85cd8f6646f52d2cd4766bda4c7f767b))


### Bug Fixes

* verify a single-part s3 etag as the md5 of the whole file ([#74](https://github.com/liopeer/cv_lakehouse/issues/74)) ([36c1c9e](https://github.com/liopeer/cv_lakehouse/commit/36c1c9e4f2f491135f5e1286110ded7cfa6ba250))

## [0.8.0](https://github.com/liopeer/cv_lakehouse/compare/v0.7.0...v0.8.0) (2026-10-11)


### Features

* **cv:** add coco, lvis and coco-wholebody, and map every open images person ([#71](https://github.com/liopeer/cv_lakehouse/issues/71)) ([fc3e4c8](https://github.com/liopeer/cv_lakehouse/commit/fc3e4c80dc02922f40b053401fca185088f6cd9d))
* **cv:** add textocr and hiertext for the text class, and list candidate datasets ([#72](https://github.com/liopeer/cv_lakehouse/issues/72)) ([77181d0](https://github.com/liopeer/cv_lakehouse/commit/77181d0f81d0eefbba8af8bfa9bd629e5ed90aa5))
* observe the lightlystudio export of each dataset ([#73](https://github.com/liopeer/cv_lakehouse/issues/73)) ([2b56a64](https://github.com/liopeer/cv_lakehouse/commit/2b56a64730958e9d7a54d4d9c92968bf505dce69))
* show asset kinds and parquet schemas in the dagster ui ([#68](https://github.com/liopeer/cv_lakehouse/issues/68)) ([752ea2f](https://github.com/liopeer/cv_lakehouse/commit/752ea2f884a46ed14f02fa9e0466e50942b6233b))

## [0.7.0](https://github.com/liopeer/cv_lakehouse/compare/v0.6.0...v0.7.0) (2026-10-11)


### ⚠ BREAKING CHANGES

* make every asset a pure function of its inputs ([#67](https://github.com/liopeer/cv_lakehouse/issues/67))

### Features

* make every asset a pure function of its inputs ([#67](https://github.com/liopeer/cv_lakehouse/issues/67)) ([782d5b0](https://github.com/liopeer/cv_lakehouse/commit/782d5b0371e3cf0aced90cd7fb009f4e07c267fd))


### Documentation

* **adr:** propose curator edits as bronze events ([#65](https://github.com/liopeer/cv_lakehouse/issues/65)) ([3c41e36](https://github.com/liopeer/cv_lakehouse/commit/3c41e361160116c37b67bd83700d09495c744c67))

## [0.6.0](https://github.com/liopeer/cv_lakehouse/compare/v0.5.0...v0.6.0) (2026-10-09)


### Features

* limit heavy I/O on a local disk with an opt-in lease ([#56](https://github.com/liopeer/cv_lakehouse/issues/56)) ([6563e17](https://github.com/liopeer/cv_lakehouse/commit/6563e17f814dcde6e9f4d24968fd9b0dcbb8ff7a))
* sort silver vectors by id, reuse them across runs, and log progress ([#57](https://github.com/liopeer/cv_lakehouse/issues/57)) ([b396559](https://github.com/liopeer/cv_lakehouse/commit/b396559183c4e60d0e24b564564dde4fc9906d8f))


### Bug Fixes

* move a release on S3 without copying directories ([#53](https://github.com/liopeer/cv_lakehouse/issues/53)) ([11e2944](https://github.com/liopeer/cv_lakehouse/commit/11e294449ed83661e104201e09ea6fc1b9cc576b))

## [0.5.0](https://github.com/liopeer/cv_lakehouse/compare/v0.4.0...v0.5.0) (2026-10-07)


### Features

* **gold-api:** serve images in stable shards, and count them ([#45](https://github.com/liopeer/cv_lakehouse/issues/45)) ([6f826f0](https://github.com/liopeer/cv_lakehouse/commit/6f826f0854ce55b036b7700d698e67c8015fbd4d))


### Bug Fixes

* **open-images:** stream the box rows one image at a time ([#47](https://github.com/liopeer/cv_lakehouse/issues/47)) ([f82ef2d](https://github.com/liopeer/cv_lakehouse/commit/f82ef2d6b2969ce42c8684ea0fe148f1cb90898c))

## [0.4.0](https://github.com/liopeer/cv_lakehouse/compare/v0.3.0...v0.4.0) (2026-10-04)


### Features

* read and write the lake through fsspec, on any root ([#30](https://github.com/liopeer/cv_lakehouse/issues/30)) ([b481b92](https://github.com/liopeer/cv_lakehouse/commit/b481b921e97e2c3f4277ab2a0171adb3c252277d))
* send triton presigned urls for a lake on an object store ([#35](https://github.com/liopeer/cv_lakehouse/issues/35)) ([d6cbd9d](https://github.com/liopeer/cv_lakehouse/commit/d6cbd9dae044470f36b34d52f8eaf7cfaa059a2f))
* stream bronze into any store, and resume downloads on s3 ([#32](https://github.com/liopeer/cv_lakehouse/issues/32)) ([235cb4f](https://github.com/liopeer/cv_lakehouse/commit/235cb4f5f1af1e1c56e7317b2cc18717ed7f68ea))
* **studio:** keep the path of a linked copy outside the lake ([#36](https://github.com/liopeer/cv_lakehouse/issues/36)) ([6b03b25](https://github.com/liopeer/cv_lakehouse/commit/6b03b257c968061fc532a659c9454845617ccc99))

## [0.3.0](https://github.com/liopeer/cv_lakehouse/compare/v0.2.0...v0.3.0) (2026-10-04)


### ⚠ BREAKING CHANGES

* split the repo into a core package and a cv domain ([#27](https://github.com/liopeer/cv_lakehouse/issues/27))
* key every box by a stable id ([#15](https://github.com/liopeer/cv_lakehouse/issues/15))

### Features

* add the gold layer ([#16](https://github.com/liopeer/cv_lakehouse/issues/16)) ([9e0ffc8](https://github.com/liopeer/cv_lakehouse/commit/9e0ffc8e255e55076a33a85119af6975ff837c15))
* apply the corrections of the curators in silver ([#20](https://github.com/liopeer/cv_lakehouse/issues/20)) ([5210392](https://github.com/liopeer/cv_lakehouse/commit/5210392891dd6e5ac37dd7fa549702be79fcaacd))
* fetch correction snapshots into bronze ([#19](https://github.com/liopeer/cv_lakehouse/issues/19)) ([251aae9](https://github.com/liopeer/cv_lakehouse/commit/251aae90670e111fb8fad6566ada8a437f31a04d))
* key every box by a stable id ([#15](https://github.com/liopeer/cv_lakehouse/issues/15)) ([c9cd024](https://github.com/liopeer/cv_lakehouse/commit/c9cd024a96772cb2e869118e4d02e8a0513622d2))
* publish the eval splits as numbered releases ([#23](https://github.com/liopeer/cv_lakehouse/issues/23)) ([2355ab4](https://github.com/liopeer/cv_lakehouse/commit/2355ab42b231bb10cb9b2bbd0ad9d66319ca1713))
* serve gold through a query api ([#17](https://github.com/liopeer/cv_lakehouse/issues/17)) ([bcfcc42](https://github.com/liopeer/cv_lakehouse/commit/bcfcc42439e3df404e8d061d9a761a3d308e4dcc))
* **studio:** add the LightlyStudio images and the sync from gold ([#18](https://github.com/liopeer/cv_lakehouse/issues/18)) ([3c63d44](https://github.com/liopeer/cv_lakehouse/commit/3c63d441461b22a8dc87ca82e1d2f34f31195bdb))
* **studio:** export the corrections of the curators ([#21](https://github.com/liopeer/cv_lakehouse/issues/21)) ([30546d6](https://github.com/liopeer/cv_lakehouse/commit/30546d62f3fa20e69283f9ee0384d45ccd758bdb))


### Performance

* reuse the embeddings of the run before in silver ([#22](https://github.com/liopeer/cv_lakehouse/issues/22)) ([ab83af2](https://github.com/liopeer/cv_lakehouse/commit/ab83af2209b6c068273f253a2e164eb100bf8add))


### Refactoring

* split the repo into a core package and a cv domain ([#27](https://github.com/liopeer/cv_lakehouse/issues/27)) ([1886a9e](https://github.com/liopeer/cv_lakehouse/commit/1886a9e53d2930e75a68cb241cb35e1f2ea0ae75))


### Build and dependencies

* add the webserver, postgres and s3 support to the app image ([#28](https://github.com/liopeer/cv_lakehouse/issues/28)) ([da4aafa](https://github.com/liopeer/cv_lakehouse/commit/da4aafabf2b5c41da8554188d01b39ce3d1bfa9d))

## [0.2.0](https://github.com/liopeer/cv_lakehouse/compare/v0.1.0...v0.2.0) (2026-09-20)


### ⚠ BREAKING CHANGES

* **triton:** drop the compose file ([#12](https://github.com/liopeer/cv_lakehouse/issues/12))

### Refactoring

* **triton:** drop the compose file ([#12](https://github.com/liopeer/cv_lakehouse/issues/12)) ([e94372c](https://github.com/liopeer/cv_lakehouse/commit/e94372c9169d28e17f994aeed004fdee92a3d1c2))

## 0.1.0 (2026-09-19)


### Features

* import cv_lakehouse ([0c94d1c](https://github.com/liopeer/cv_lakehouse/commit/0c94d1c33cde95b1217b9b0bdbeb237707915fa6))
* **triton:** release cuda and rocm images ([#4](https://github.com/liopeer/cv_lakehouse/issues/4)) ([7e3f074](https://github.com/liopeer/cv_lakehouse/commit/7e3f074120f46a320daaec1e2a96b830391c720a))


### Build and dependencies

* **triton:** add cuda and rocm base images ([#5](https://github.com/liopeer/cv_lakehouse/issues/5)) ([488729f](https://github.com/liopeer/cv_lakehouse/commit/488729f0f1452d208be809f6303091584d6a14d3))
