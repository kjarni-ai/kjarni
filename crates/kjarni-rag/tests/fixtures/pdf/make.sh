#!/usr/bin/env bash
# Rebuilds the PDF fixtures for the loader's tests. Needs pdflatex, mutool and gs.
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cat > "$work/single.tex" <<'TEX'
\pdfcompresslevel=9
\documentclass{article}
\pagestyle{empty}
\begin{document}
The kitchen renovation budget is twelve thousand euros.

\newpage
Page two is about the garden: plant the apple trees in April.
\end{document}
TEX

cat > "$work/columns.tex" <<'TEX'
\pdfcompresslevel=9
\documentclass[twocolumn]{article}
\pagestyle{empty}
\begin{document}
Left column. The heat pump draws two kilowatts at full load and runs mostly at night when electricity is cheapest.
\newpage
Right column. The solar panels on the roof produce enough in summer to cover the whole household consumption.
\end{document}
TEX

for t in single columns; do
  (cd "$work" && pdflatex -interaction=batchmode "$t.tex" >/dev/null)
  cp "$work/$t.pdf" "$t.pdf"
done

# A page that is only a picture of text, as a scanner makes.
gs -q -dNOPAUSE -dBATCH -sDEVICE=jpeggray -dJPEGQ=30 -r30 -dFirstPage=1 -dLastPage=1 \
  -o "$work/page.jpg" single.pdf
mutool convert -o scanned.pdf "$work/page.jpg"

# Needs a password to open.
gs -q -dNOPAUSE -dBATCH -sDEVICE=pdfwrite -dEncryptionR=3 -dKeyLength=128 \
  -sOwnerPassword=owner -sUserPassword=secret -o encrypted.pdf single.pdf
# Encrypted, but with an empty password to open: readers open it without asking.
gs -q -dNOPAUSE -dBATCH -sDEVICE=pdfwrite -dEncryptionR=3 -dKeyLength=128 \
  -sOwnerPassword=owner -sUserPassword= -o owner-only.pdf single.pdf
# AES encryption as mutool writes it, which the PDF parser cannot decrypt.
mutool clean -E aes-128 -U "" -O owner single.pdf aes.pdf
