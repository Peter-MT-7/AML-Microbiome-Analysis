#!/usr/bin/env bash
set -e

# ======== 按需修改 ========
SAMPLES="S1 S2 S3"                       # 样品名,原始数据为 ${RAW}/${S}_R1.fq.gz 和 _R2.fq.gz
RAW=/data/raw
HUMAN_IDX=/db/human/GRCh38              # bowtie2 人源索引前缀
GMS_MODEL=/software/MetaGeneMark/MetaGeneMark_v1.mod
OUT=/data/result
T=16
# ==========================

mkdir -p $OUT/{fastp,clean,megahit,orf,catalogue,mapping}

for S in $SAMPLES; do
    # 1. fastp 质控
    fastp -i $RAW/${S}_R1.fq.gz -I $RAW/${S}_R2.fq.gz \
          -o $OUT/fastp/${S}_R1.fq.gz -O $OUT/fastp/${S}_R2.fq.gz \
          --detect_adapter_for_pe -q 20 -u 40 -n 5 -l 50 -w $T \
          -j $OUT/fastp/$S.json -h $OUT/fastp/$S.html

    # 2. bowtie2 去除人源序列(保留未比对上的 reads)
    bowtie2 -p $T --very-sensitive -x $HUMAN_IDX \
            -1 $OUT/fastp/${S}_R1.fq.gz -2 $OUT/fastp/${S}_R2.fq.gz \
            --un-conc-gz $OUT/clean/${S}_clean_%.fq.gz -S /dev/null

    # 3. MEGAHIT 组装
    megahit -1 $OUT/clean/${S}_clean_1.fq.gz -2 $OUT/clean/${S}_clean_2.fq.gz \
            -t $T --min-contig-len 500 -o $OUT/megahit/$S --out-prefix $S

    # 4. MetaGeneMark ORF 预测,基因重命名为 样品名_序号,并去掉 <100bp 的基因
    gmhmmp -a -d -f G -m $GMS_MODEL \
           -A $OUT/orf/$S.faa -D $OUT/orf/$S.raw.fna \
           -o $OUT/orf/$S.gff $OUT/megahit/$S/$S.contigs.fa
    awk -v s=$S '
        function out() { if (seq != "" && length(seq) >= 100) { n++; print ">" s "_" n; print seq } }
        /^>/ { out(); seq=""; next }
        { seq = seq $0 }
        END { out() }' $OUT/orf/$S.raw.fna > $OUT/orf/$S.genes.fna
done

# 5. CD-HIT 去冗余,得到初始基因集
cat $OUT/orf/*.genes.fna > $OUT/catalogue/all_genes.fna
cd-hit-est -i $OUT/catalogue/all_genes.fna -o $OUT/catalogue/gene_catalogue.fna \
           -c 0.95 -aS 0.9 -G 0 -g 1 -n 9 -d 0 -M 0 -T $T

# 6. 构建基因集索引
bowtie2-build --threads $T $OUT/catalogue/gene_catalogue.fna $OUT/mapping/gene_catalogue

# 7. 各样品 clean data 比对到基因集,统计每个基因的 reads 数
for S in $SAMPLES; do
    bowtie2 -p $T --very-sensitive -x $OUT/mapping/gene_catalogue \
            -1 $OUT/clean/${S}_clean_1.fq.gz -2 $OUT/clean/${S}_clean_2.fq.gz \
        | samtools view -b -F 2308 - \
        | samtools sort -@ $T -o $OUT/mapping/$S.bam -
    samtools index $OUT/mapping/$S.bam
    samtools idxstats $OUT/mapping/$S.bam | grep -v '^\*' | cut -f1,3 > $OUT/mapping/$S.counts.tsv
done

