#!/bin/sh
set -eu
mkdir -p "$1"
tar -xf "$2" -C "$1"
