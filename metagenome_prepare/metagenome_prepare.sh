#!/usr/bin/env bash
set -e

# ================
SAMPLES="S1 S2 S3"                     
RAW=/data/raw
HUMAN_IDX=/db/human/GRCh38             
GMS_MODEL=/software/MetaGeneMark/MetaGeneMark_v1.mod
OUT=/data/result
T=16
# ==========================

mkdir -p $OUT/{fastp,clean,megahit,orf,catalogue,mapping}

for S in $SAMPLES; do
    # Quality control using fastp
    fastp -i $RAW/${S}_R1.fq.gz -I $RAW/${S}_R2.fq.gz \
          -o $OUT/fastp/${S}_R1.fq.gz -O $OUT/fastp/${S}_R2.fq.gz \
          --detect_adapter_for_pe -q 20 -u 30 -n 5 -l 90 -w $T \
          -j $OUT/fastp/$S.json -h $OUT/fastp/$S.html

    # Removal of human-derived sequences using Bowtie2 (retaining unmapped reads)
    bowtie2 -p $T --very-sensitive -x $HUMAN_IDX \
            -1 $OUT/fastp/${S}_R1.fq.gz -2 $OUT/fastp/${S}_R2.fq.gz \
            --un-conc-gz $OUT/clean/${S}_clean_%.fq.gz -S /dev/null

    # Metagenomic assembly using MEGAHIT
    megahit -1 $OUT/clean/${S}_clean_1.fq.gz -2 $OUT/clean/${S}_clean_2.fq.gz \
            -t $T --min-contig-len 500 -o $OUT/megahit/$S --out-prefix $S

    #  ORF prediction using MetaGeneMark and removal of genes shorter than 100 bp
    gmhmmp -a -d -f G -m $GMS_MODEL \
           -A $OUT/orf/$S.faa -D $OUT/orf/$S.raw.fna \
           -o $OUT/orf/$S.gff $OUT/megahit/$S/$S.contigs.fa
    awk -v s=$S '
        function out() { if (seq != "" && length(seq) >= 100) { n++; print ">" s "_" n; print seq } }
        /^>/ { out(); seq=""; next }
        { seq = seq $0 }
        END { out() }' $OUT/orf/$S.raw.fna > $OUT/orf/$S.genes.fna
done

# Gene clustering and redundancy removal using CD-HIT
cat $OUT/orf/*.genes.fna > $OUT/catalogue/all_genes.fna
cd-hit-est -i $OUT/catalogue/all_genes.fna -o $OUT/catalogue/gene_catalogue.fna \
           -c 0.9 -aS 0.9 -G 0 -g 1 -d 0 -M 0 -T $T

# Sequence alignment using DIAMOND and construction of the gene catalog index
[ -f $OUT/annotation/nr.dmnd ] || diamond makedb --in $NR_FASTA -d $OUT/annotation/nr -p $T
diamond blastx -d $OUT/annotation/nr -q $OUT/catalogue/gene_catalogue.fna \
	        -e 1e-5 -f 6 -p $T -o $OUT/annotation/gene_vs_nr.m8
bowtie2-build --threads $T $OUT/catalogue/gene_catalogue.fna $OUT/mapping/gene_catalogue

# Mapping of clean reads from each sample against the gene catalog and quantification of read counts
for S in $SAMPLES; do
    bowtie2 -p $T --end-to-end --sensitive -x $OUT/mapping/gene_catalogue \
            -1 $OUT/clean/${S}_clean_1.fq.gz -2 $OUT/clean/${S}_clean_2.fq.gz \
        | samtools view -b -F 2308 - \
        | samtools sort -@ $T -o $OUT/mapping/$S.bam -
    samtools index $OUT/mapping/$S.bam
    samtools idxstats $OUT/mapping/$S.bam | grep -v '^\*' | cut -f1,3 > $OUT/mapping/$S.counts.tsv
done

