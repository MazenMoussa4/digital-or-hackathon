#!/bin/bash
#SBATCH -J or_colmap_pkg
#SBATCH -p small
#SBATCH -c 32
#SBATCH --mem=48G
#SBATCH -t 01:30:00
#SBATCH --exclude=htc-cmp303
#SBATCH -o /scratch/htc/skhawari/medtech_or/logs/colmap_pkg_%j.log
# Pre-reconstruction package for other GPU servers: images (full and 2 MP), matched database, metadata, scripts. CPU only.
# Reads the dataset, never writes to it. Does not touch the live database (uses the backup copy).
set -euo pipefail
W=/scratch/htc/skhawari/medtech_or; DS=$W/or_dataset_v1; S=$W/scripts; PY=/scratch/htc/skhawari/envs/medtech/tools/bin/python
ST=$W/work/colmap_stage; R=$ST/or_colmap; OUT="$W/Exports/colmap_package"; STATUS="/scratch/htc/skhawari/Hackathon MedTech/STATUS.md"
PART=${1:-all}
stamp(){ echo "[$(date +%F\ %T)] $*"; }
TAR="tar --owner=0 --group=0 --numeric-owner"
mkdir -p "$OUT" $R/colmap
PHOTO=$(awk -F, 'NR>1 && $3=="photo"{print $2}' $DS/manifest.csv | sort -u); VIDEO=$(awk -F, 'NR>1 && $3=="video"{print $2}' $DS/manifest.csv | sort -u)
if [ $PART = all ]; then
  stamp "full-resolution image archives (background)"
  ( cd $DS && $TAR -cf "$OUT/or_images_full_photos.tar.tmp" --transform 's,^images,or_colmap/images,' $(for g in $PHOTO; do echo images/$g; done) && mv "$OUT/or_images_full_photos.tar.tmp" "$OUT/or_images_full_photos.tar" \
    && $TAR -cf "$OUT/or_images_full_video.tar.tmp" --transform 's,^images,or_colmap/images,' $(for g in $VIDEO; do echo images/$g; done) && mv "$OUT/or_images_full_video.tar.tmp" "$OUT/or_images_full_video.tar" ) &
  FULL=$!
  stamp "database: copy of the fully matched backup, focal priors corrected"
  cp $DS/colmap/backup/database_matched.db $R/colmap/database.db
  $PY $S/fix_priors.py $R/colmap/database.db
  $PY -c "
import sqlite3; c = sqlite3.connect('$R/colmap/database.db'); print('journal', c.execute('pragma journal_mode=DELETE').fetchone()[0], '| quick_check', c.execute('pragma quick_check').fetchone()[0])"
  rm -f $R/colmap/database.db-wal $R/colmap/database.db-shm
fi
stamp "metadata, masks, scripts"
$PY $S/package_colmap.py meta $R
if grep -rIl --exclude=database.db -e "/scratch/" -e "skhawari" -e "htc-" $R --exclude-dir=images_2mp; then stamp "WARNING: site-specific strings in the files above"; fi
[ -z "$(find $R -type l)" ] || { stamp "symlinks in the stage"; exit 1; }
( cd $ST && $TAR -cf - or_colmap/README.md or_colmap/manifest.csv or_colmap/meta or_colmap/masks or_colmap/masks_2mp or_colmap/scripts or_colmap/methods \
    --exclude=database.db or_colmap/colmap | pigz -6 > "$OUT/or_colmap_meta.tar.gz" )
cp $R/README.md "$OUT/README.md"
if [ $PART = all ]; then
  stamp "database archive"
  ( cd $ST && $TAR -cf - or_colmap/colmap/database.db | pigz -1 -p 32 > "$OUT/or_colmap_database.tar.gz.tmp" ) && mv "$OUT/or_colmap_database.tar.gz.tmp" "$OUT/or_colmap_database.tar.gz"
  stamp "2 MP images"
  rm -rf $R/images_2mp; $PY $S/portable/make_2mp.py $DS/images $R/images_2mp 30
  ( cd $ST && $TAR -cf "$OUT/or_images_2mp.tar.tmp" or_colmap/images_2mp ) && mv "$OUT/or_images_2mp.tar.tmp" "$OUT/or_images_2mp.tar"
  wait $FULL
fi
stamp "checksums and download instructions"
cd "$OUT"; ls or_*.tar or_*.tar.gz | xargs -P 5 -n 1 sha256sum | sort -k2 > SHA256SUMS
H=skhawari@htc-login03.zib.de; P=/scratch/htc/skhawari/medtech_or/Exports/colmap_package
{ echo "# Download"; echo; echo "| File | Size | Files inside |"; echo "|---|---|---|"
  for f in or_colmap_meta.tar.gz or_colmap_database.tar.gz or_images_2mp.tar or_images_full_photos.tar or_images_full_video.tar; do
    n=$( (case $f in *.gz) pigz -dc $f;; *) cat $f;; esac) | tar -t | grep -vc '/$' ); echo "| \`$f\` | $(du -h --apparent-size $f | cut -f1) | $n |"; done
  echo; echo "Smallest useful set (2 MP): meta + database + \`or_images_2mp.tar\`. Mapping alone needs only meta + database."; echo
  echo '```bash'; echo "# everything"; echo "rsync -avP $H:$P/ ./colmap_package/"
  echo "# or file by file"; for f in or_colmap_meta.tar.gz or_colmap_database.tar.gz or_images_2mp.tar or_images_full_photos.tar or_images_full_video.tar SHA256SUMS README.md; do echo "scp $H:$P/$f ."; done
  echo "# verify and unpack"; echo "sha256sum -c SHA256SUMS"; echo "for f in or_colmap_meta.tar.gz or_colmap_database.tar.gz; do tar xzf \$f; done"; echo "for f in or_images_*.tar; do tar xf \$f; done"; echo '```'
  echo; echo "Then follow \`or_colmap/README.md\`."; echo; echo '```'; cat SHA256SUMS; echo '```'; } > DOWNLOAD.md
cat DOWNLOAD.md
echo "- $(date '+%F %H:%M') COLMAP-ready package for other servers written to \`Exports/colmap_package/\` (job $SLURM_JOB_ID, part $PART): $(du -sh --apparent-size . | cut -f1); see \`DOWNLOAD.md\` there." >> "$STATUS"
stamp done
