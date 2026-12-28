#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if ! command -v libreoffice >/dev/null 2>&1; then
  echo 'LibreOffice Writer is required in WSL for DOCX to PDF rendering.' >&2
  exit 1
fi
libreoffice "-env:UserInstallation=file:///tmp/xlav-render-$(id -u)-$$" --headless --convert-to pdf --outdir "$PWD/chapter4" "$PWD/chapter4/Chuong_4_Dataset_va_Cai_dat.docx"
