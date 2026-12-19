# Changelog

## [0.5.0](https://github.com/liopeer/cv_lakehouse/compare/triton-v0.4.2...triton-v0.5.0) (2026-12-19)


### Features

* **triton:** report the preprocessing of the image model ([#96](https://github.com/liopeer/cv_lakehouse/issues/96)) ([2df98e4](https://github.com/liopeer/cv_lakehouse/commit/2df98e432f02b50a84a47f4867829dacbb9d7e4c))

## [0.4.2](https://github.com/liopeer/cv_lakehouse/compare/triton-v0.4.1...triton-v0.4.2) (2026-10-12)


### Bug Fixes

* **triton:** keep one pixel of a crop that misses the image ([#79](https://github.com/liopeer/cv_lakehouse/issues/79)) ([2218057](https://github.com/liopeer/cv_lakehouse/commit/221805728690cccf26e29c4028f22ba935ba5631))

## [0.4.1](https://github.com/liopeer/cv_lakehouse/compare/triton-v0.4.0...triton-v0.4.1) (2026-10-09)


### Bug Fixes

* **triton:** clear the shared memory that a killed triton left behind ([#44](https://github.com/liopeer/cv_lakehouse/issues/44)) ([fbc5e05](https://github.com/liopeer/cv_lakehouse/commit/fbc5e058904afe2cd8efee3280dcc5ed66f64017))

## [0.4.0](https://github.com/liopeer/cv_lakehouse/compare/triton-v0.3.0...triton-v0.4.0) (2026-10-05)


### Features

* **triton:** run the rocm image on torch with torch.compile ([#42](https://github.com/liopeer/cv_lakehouse/issues/42)) ([48dd400](https://github.com/liopeer/cv_lakehouse/commit/48dd4006d6bc042cab7f7bff944ecc0d2c479145))

## [0.3.0](https://github.com/liopeer/cv_lakehouse/compare/triton-v0.2.0...triton-v0.3.0) (2026-10-04)


### Features

* **triton:** fetch image urls, and crop image bytes ([#33](https://github.com/liopeer/cv_lakehouse/issues/33)) ([558394c](https://github.com/liopeer/cv_lakehouse/commit/558394c395e2c072b9484b1bc87089dad0a09e6b))

## [0.2.0](https://github.com/liopeer/cv_lakehouse/compare/triton-v0.1.0...triton-v0.2.0) (2026-09-20)


### ⚠ BREAKING CHANGES

* **triton:** drop the compose file ([#12](https://github.com/liopeer/cv_lakehouse/issues/12))

### Bug Fixes

* **triton:** decode every image on the cpu ([#11](https://github.com/liopeer/cv_lakehouse/issues/11)) ([8289753](https://github.com/liopeer/cv_lakehouse/commit/8289753b6501e0a02aca864af28aebfd7a48828b))
* **triton:** start a released image with make up ([#8](https://github.com/liopeer/cv_lakehouse/issues/8)) ([c17141b](https://github.com/liopeer/cv_lakehouse/commit/c17141b7b8e7af3c3880fac733e35b27a369640d))
* **triton:** stop compose from creating the lake root ([#10](https://github.com/liopeer/cv_lakehouse/issues/10)) ([2d5933e](https://github.com/liopeer/cv_lakehouse/commit/2d5933e965aee1068412bc68dec9ca07f2c3877e))


### Refactoring

* **triton:** drop the compose file ([#12](https://github.com/liopeer/cv_lakehouse/issues/12)) ([e94372c](https://github.com/liopeer/cv_lakehouse/commit/e94372c9169d28e17f994aeed004fdee92a3d1c2))

## 0.1.0 (2026-09-19)


### Features

* import cv_lakehouse ([0c94d1c](https://github.com/liopeer/cv_lakehouse/commit/0c94d1c33cde95b1217b9b0bdbeb237707915fa6))
* **triton:** release cuda and rocm images ([#4](https://github.com/liopeer/cv_lakehouse/issues/4)) ([7e3f074](https://github.com/liopeer/cv_lakehouse/commit/7e3f074120f46a320daaec1e2a96b830391c720a))


### Bug Fixes

* **triton:** make the base images build ([#6](https://github.com/liopeer/cv_lakehouse/issues/6)) ([a3e1c02](https://github.com/liopeer/cv_lakehouse/commit/a3e1c023617a339089f627cf91ae57a0fa41a042))


### Build and dependencies

* **triton:** add cuda and rocm base images ([#5](https://github.com/liopeer/cv_lakehouse/issues/5)) ([488729f](https://github.com/liopeer/cv_lakehouse/commit/488729f0f1452d208be809f6303091584d6a14d3))
