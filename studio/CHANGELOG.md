# Changelog

## [0.9.0](https://github.com/liopeer/cv_lakehouse/compare/studio-v0.8.0...studio-v0.9.0) (2026-12-20)


### ⚠ BREAKING CHANGES

* mirror each layer in lightlystudio and review only exports ([#149](https://github.com/liopeer/cv_lakehouse/issues/149))

### Features

* mirror each layer in lightlystudio and review only exports ([#149](https://github.com/liopeer/cv_lakehouse/issues/149)) ([6e50288](https://github.com/liopeer/cv_lakehouse/commit/6e50288fc378bac077a89ade958015e2094dc18b))
* **studio:** publish the events of export datasets with root synsets ([#146](https://github.com/liopeer/cv_lakehouse/issues/146)) ([f083f96](https://github.com/liopeer/cv_lakehouse/commit/f083f96878c4265d59a9edd8f9566b29c1538b09))
* **studio:** sync studio exports into editable datasets ([#145](https://github.com/liopeer/cv_lakehouse/issues/145)) ([ac45952](https://github.com/liopeer/cv_lakehouse/commit/ac459529c3e829ea469bb843aaa63a982b3093ec))
* **studio:** tag images with their gold findings ([#150](https://github.com/liopeer/cv_lakehouse/issues/150)) ([0db7b3f](https://github.com/liopeer/cv_lakehouse/commit/0db7b3fd7e76da320766f74dcba063bc2c6a6830))


### Documentation

* describe curated edits and reviews ([#138](https://github.com/liopeer/cv_lakehouse/issues/138)) ([861d405](https://github.com/liopeer/cv_lakehouse/commit/861d4054e637340321b28a223dda4804963b0bde))

## [0.8.0](https://github.com/liopeer/cv_lakehouse/compare/studio-v0.7.0...studio-v0.8.0) (2026-12-19)


### ⚠ BREAKING CHANGES

* **studio:** export event schema 2 with synsets, supersedes and reviews ([#137](https://github.com/liopeer/cv_lakehouse/issues/137))
* **studio:** sync silver read-only and gold with its box members ([#136](https://github.com/liopeer/cv_lakehouse/issues/136))

### Features

* **studio:** export event schema 2 with synsets, supersedes and reviews ([#137](https://github.com/liopeer/cv_lakehouse/issues/137)) ([6e7c197](https://github.com/liopeer/cv_lakehouse/commit/6e7c197c0979593002c44e7202a95165b7acd661))
* **studio:** sync silver read-only and gold with its box members ([#136](https://github.com/liopeer/cv_lakehouse/issues/136)) ([d7bf7fe](https://github.com/liopeer/cv_lakehouse/commit/d7bf7fe0fcd9c47fe80546aa5f5bdaf79068eee9))

## [0.7.0](https://github.com/liopeer/cv_lakehouse/compare/studio-v0.6.0...studio-v0.7.0) (2026-12-19)


### ⚠ BREAKING CHANGES

* **studio:** sync one studio dataset per gold group ([#122](https://github.com/liopeer/cv_lakehouse/issues/122))

### Features

* **studio:** sync one studio dataset per gold group ([#122](https://github.com/liopeer/cv_lakehouse/issues/122)) ([e46889a](https://github.com/liopeer/cv_lakehouse/commit/e46889a1d7166179c335bd4dd8989cb8a07f09d1))

## [0.6.0](https://github.com/liopeer/cv_lakehouse/compare/studio-v0.5.0...studio-v0.6.0) (2026-12-06)


### ⚠ BREAKING CHANGES

* **studio:** upgrade lightly-studio to 1.5.0 and duckdb to 2 ([#87](https://github.com/liopeer/cv_lakehouse/issues/87))

### Build and dependencies

* **studio:** upgrade lightly-studio to 1.5.0 and duckdb to 2 ([#87](https://github.com/liopeer/cv_lakehouse/issues/87)) ([b8db24d](https://github.com/liopeer/cv_lakehouse/commit/b8db24d2749c799034198811f1454c471273424e))

## [0.5.0](https://github.com/liopeer/cv_lakehouse/compare/studio-v0.4.0...studio-v0.5.0) (2026-10-11)


### ⚠ BREAKING CHANGES

* make every asset a pure function of its inputs ([#67](https://github.com/liopeer/cv_lakehouse/issues/67))

### Features

* make every asset a pure function of its inputs ([#67](https://github.com/liopeer/cv_lakehouse/issues/67)) ([782d5b0](https://github.com/liopeer/cv_lakehouse/commit/782d5b0371e3cf0aced90cd7fb009f4e07c267fd))


### Bug Fixes

* **studio:** keep the box merge fast on the first sync of a split ([#63](https://github.com/liopeer/cv_lakehouse/issues/63)) ([65e524d](https://github.com/liopeer/cv_lakehouse/commit/65e524d4f3c3d5def2e1ac014e57fd3837cc13ef))

## [0.4.0](https://github.com/liopeer/cv_lakehouse/compare/studio-v0.3.0...studio-v0.4.0) (2026-10-08)


### Features

* **studio:** read the page sizes of the sync from the environment ([#51](https://github.com/liopeer/cv_lakehouse/issues/51)) ([febe892](https://github.com/liopeer/cv_lakehouse/commit/febe892bf292451246010643870a784ed5c875f3))

## [0.3.0](https://github.com/liopeer/cv_lakehouse/compare/studio-v0.2.0...studio-v0.3.0) (2026-10-07)


### Features

* **studio:** split a dataset over 500k images into shards ([#48](https://github.com/liopeer/cv_lakehouse/issues/48)) ([df6380b](https://github.com/liopeer/cv_lakehouse/commit/df6380bc5ce80bc5e5d09106cbe2417ef1658aa1))

## [0.2.0](https://github.com/liopeer/cv_lakehouse/compare/studio-v0.1.0...studio-v0.2.0) (2026-10-04)


### Features

* **studio:** keep the path of a linked copy outside the lake ([#36](https://github.com/liopeer/cv_lakehouse/issues/36)) ([6b03b25](https://github.com/liopeer/cv_lakehouse/commit/6b03b257c968061fc532a659c9454845617ccc99))

## 0.1.0 (2026-10-04)


### ⚠ BREAKING CHANGES

* split the repo into a core package and a cv domain ([#27](https://github.com/liopeer/cv_lakehouse/issues/27))

### Features

* publish the eval splits as numbered releases ([#23](https://github.com/liopeer/cv_lakehouse/issues/23)) ([2355ab4](https://github.com/liopeer/cv_lakehouse/commit/2355ab42b231bb10cb9b2bbd0ad9d66319ca1713))
* **studio:** add the LightlyStudio images and the sync from gold ([#18](https://github.com/liopeer/cv_lakehouse/issues/18)) ([3c63d44](https://github.com/liopeer/cv_lakehouse/commit/3c63d441461b22a8dc87ca82e1d2f34f31195bdb))
* **studio:** export the corrections of the curators ([#21](https://github.com/liopeer/cv_lakehouse/issues/21)) ([30546d6](https://github.com/liopeer/cv_lakehouse/commit/30546d62f3fa20e69283f9ee0384d45ccd758bdb))


### Refactoring

* split the repo into a core package and a cv domain ([#27](https://github.com/liopeer/cv_lakehouse/issues/27)) ([1886a9e](https://github.com/liopeer/cv_lakehouse/commit/1886a9e53d2930e75a68cb241cb35e1f2ea0ae75))
