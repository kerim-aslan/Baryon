.PHONY: ci fmt clippy clippy-new license test doc observer help

ci:
	cargo xtask ci

fmt:
	cargo xtask fmt

clippy:
	cargo xtask clippy

clippy-new:
	cargo xtask clippy-new

license:
	cargo xtask license

test:
	cargo xtask test

doc:
	cargo xtask doc

observer:
	cargo xtask observer

help:
	cargo xtask help
