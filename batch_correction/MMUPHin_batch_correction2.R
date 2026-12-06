
#!/usr/bin/env Rscript

############################################################
# MMUPHin batch correction for gut metagenomic data
#
# Input:
#   abundance.tsv : feature x sample matrix
#   metadata.tsv  : sample, cohort, group
#
# Output:
#   01_original_abundance.tsv
#   02_batch_corrected_abundance.tsv
#   03_metadata_matched.tsv
#   04_PCoA_before.pdf
#   05_PCoA_after.pdf
#   06_PERMANOVA_before.txt
#   07_PERMANOVA_after.txt
#   08_PCoA_coordinates_before.tsv
#   09_PCoA_coordinates_after.tsv
#   10_MMUPHin_model.rds
############################################################

rm(list = ls())
options(stringsAsFactors = FALSE)

############################
# 1. User parameters
############################

ABUNDANCE_FILE <- "use_Unigenes.absolute.s2.xls"
METADATA_FILE  <- "mess.txt"

OUTDIR <- "MMUPHin_results"

# Input data type:
# "relative" = relative abundance
# "counts"   = raw read counts / feature counts

INPUT_TYPE <- "counts"

# Minimum total abundance
MIN_TOTAL <- 0

# Metadata columns
SAMPLE_COL <- "sample"
BATCH_COL  <- "cohort"
GROUP_COL  <- "group"

# MMUPHin parameters
ZERO_INFLATION <- TRUE

set.seed(123)

############################
# 2. Install / load packages
############################

if (!requireNamespace("BiocManager", quietly = TRUE)) {
    install.packages("BiocManager")
}

if (!requireNamespace("MMUPHin", quietly = TRUE)) {
    BiocManager::install("MMUPHin", ask = FALSE,
                         update = FALSE)
}

packages <- c("vegan", "ggplot2")

for (p in packages) {
    if (!requireNamespace(p, quietly = TRUE)) {
        install.packages(p)
    }
}

library(MMUPHin)
library(vegan)
library(ggplot2)

dir.create(OUTDIR, showWarnings = FALSE,
           recursive = TRUE)

############################
# 3. Read abundance matrix
############################

message("Reading abundance matrix...")

abd_df <- read.delim(
    ABUNDANCE_FILE,
    header = TRUE,
    check.names = FALSE,
    stringsAsFactors = FALSE,
    quote = ""
)

if (ncol(abd_df) < 3) {
    stop("Abundance matrix has too few columns.")
}

feature_names <- abd_df[[1]]

if (anyDuplicated(feature_names)) {
    stop("Duplicated feature names detected.")
}

x <- as.matrix(abd_df[, -1, drop = FALSE])

rownames(x) <- feature_names

storage.mode(x) <- "numeric"

if (any(!is.finite(x))) {
    stop("Abundance matrix contains NA/Inf values.")
}

if (any(x < 0)) {
    stop("Negative abundance values detected.")
}

# Remove features with zero total abundance
x <- x[rowSums(x) > 0, , drop = FALSE]

############################
# 4. Read metadata
############################

message("Reading metadata...")

meta <- read.delim(
    METADATA_FILE,
    header = TRUE,
    check.names = FALSE,
    stringsAsFactors = FALSE
)

required_cols <- c(
    SAMPLE_COL,
    BATCH_COL,
    GROUP_COL
)

missing_cols <- setdiff(required_cols, colnames(meta))

if (length(missing_cols) > 0) {
    stop(
        "Missing metadata columns: ",
        paste(missing_cols, collapse = ", ")
    )
}

if (anyDuplicated(meta[[SAMPLE_COL]])) {
    stop("Duplicated sample IDs in metadata.")
}

rownames(meta) <- meta[[SAMPLE_COL]]

# Match samples
ids <- intersect(colnames(x), rownames(meta))

if (length(ids) < 4) {
    stop("Too few matched samples.")
}

message("Abundance samples: ", ncol(x))
message("Metadata samples: ", nrow(meta))
message("Matched samples: ", length(ids))

# Keep the same sample order
x <- x[, ids, drop = FALSE]
meta <- meta[ids, , drop = FALSE]

stopifnot(identical(colnames(x), rownames(meta)))

############################
# 5. Metadata preprocessing
############################

meta[[BATCH_COL]] <- factor(meta[[BATCH_COL]])
meta[[GROUP_COL]] <- factor(meta[[GROUP_COL]])

if (anyNA(meta[[BATCH_COL]]) ||
    anyNA(meta[[GROUP_COL]])) {
    stop("Missing batch/group information.")
}

message("\nBatch distribution:")
print(table(meta[[BATCH_COL]]))

message("\nGroup distribution:")
print(table(meta[[GROUP_COL]]))

message("\nBatch x Group:")
print(table(meta[[BATCH_COL]], meta[[GROUP_COL]]))

if (nlevels(meta[[BATCH_COL]]) < 2) {
    stop("At least two batches are required.")
}

if (nlevels(meta[[GROUP_COL]]) < 2) {
    stop("At least two biological groups are required.")
}

# Check complete confounding
if (all(rowSums(table(
    meta[[BATCH_COL]],
    meta[[GROUP_COL]]
) > 0) == 1)) {
    warning(
        "Each batch contains only one disease group. ",
        "Batch and disease may be confounded. ",
        "Interpret correction results cautiously."
    )
}

############################
# 6. Data preprocessing
############################

message("\nPreprocessing abundance matrix...")

# Remove low-prevalence features
prevalence <- rowMeans(x > 0)

keep <- rowSums(x) >= MIN_TOTAL

x <- x[keep, , drop = FALSE]
x <- round(x)
if (nrow(x) < 2) {
    stop("Too few features after filtering.")
}

# Relative abundance normalization
if (INPUT_TYPE == "relative") {

    sample_totals <- colSums(x)

    if (any(sample_totals <= 0)) {
        stop("Some samples have zero total abundance.")
    }

    x <- sweep(
        x,
        2,
        sample_totals,
        "/"
    )

} else if (INPUT_TYPE == "counts") {

    if (any(colSums(x) <= 0)) {
        stop("Some samples have zero total counts.")
    }

} else {
    stop("INPUT_TYPE must be relative or counts.")
}

message("Retained features: ", nrow(x))
message("Retained samples: ", ncol(x))

############################
# 7. Save original matrix
############################

write.table(
    data.frame(Feature = rownames(x), x,
               check.names = FALSE),
    file = file.path(
        OUTDIR,
        "01_original_abundance.tsv"
    ),
    sep = "\t",
    quote = FALSE,
    row.names = FALSE
)

write.table(
    meta,
    file = file.path(
        OUTDIR,
        "03_metadata_matched.tsv"
    ),
    sep = "\t",
    quote = FALSE,
    col.names = NA
)

############################
# 8. MMUPHin batch correction
############################

message("\nStarting MMUPHin batch correction...")

fit <- MMUPHin::adjust_batch(

    feature_abd = x,

    batch = BATCH_COL,

    covariates = GROUP_COL,

    data = meta,

    control = list(
        zero_inflation = ZERO_INFLATION,
        diagnostic_plot = file.path(
            OUTDIR,
            "MMUPHin_diagnostic.pdf"
        ),
        verbose = TRUE
    )
)

# Extract corrected abundance
x_adj <- fit$feature_abd_adj

# Ensure sample order
x_adj <- x_adj[
    rownames(x_adj),
    colnames(x),
    drop = FALSE
]

if (any(!is.finite(x_adj)) || any(x_adj < 0)) {
    stop("Invalid values in corrected abundance matrix.")
}

message("MMUPHin correction completed.")

############################
# 9. Save corrected matrix
############################

write.table(
    data.frame(Feature = rownames(x_adj), x_adj,
               check.names = FALSE),
    file = file.path(
        OUTDIR,
        "02_batch_corrected_abundance.tsv"
    ),
    sep = "\t",
    quote = FALSE,
    row.names = FALSE
)

saveRDS(
    fit,
    file = file.path(
        OUTDIR,
        "10_MMUPHin_model.rds"
    )
)

############################
# 10. PCoA visualization
############################

plot_pcoa <- function(mat, metadata, filename,
                      title_text) {

    # 1. Feature x sample -> sample x feature
    mat <- t(mat)

    # 2. Remove zero-abundance features
    mat <- mat[, colSums(mat) > 0,
               drop = FALSE]

    if (ncol(mat) < 2) {
        stop("Too few features for PCoA.")
    }

    # 3. Normalize each sample to relative abundance
    # Important for raw count input
    mat <- vegan::decostand(
        mat,
        method = "total"
    )

    # 4. Bray-Curtis distance
    d <- vegan::vegdist(
        mat,
        method = "bray"
    )

    # 5. PCoA
    ord <- cmdscale(
        d,
        k = 2,
        eig = TRUE
    )

    eig <- ord$eig
    positive_eig <- eig[eig > 0]

    if (length(positive_eig) < 2) {
        stop("Insufficient positive PCoA eigenvalues.")
    }

    variance <- positive_eig / sum(positive_eig) * 100

    # 6. Coordinates
    coords <- as.data.frame(ord$points)

    colnames(coords) <- c("PCoA1", "PCoA2")

    coords$sample <- rownames(coords)

    # 7. Match metadata by sample ID
    meta_plot <- metadata[
        coords$sample,
        ,
        drop = FALSE
    ]

    # Remove duplicated sample column
    meta_plot <- meta_plot[
        ,
        setdiff(colnames(meta_plot), SAMPLE_COL),
        drop = FALSE
    ]

    # Ensure unique column names
    colnames(meta_plot) <- make.unique(
        colnames(meta_plot)
    )

    # 8. Merge data
    coords <- cbind(
        coords,
        meta_plot
    )

    # Final duplicate-name check
    if (anyDuplicated(colnames(coords))) {
        stop("Duplicate column names remain in PCoA data.")
    }

    # 9. Plot
    p <- ggplot(
        coords,
        aes(
            x = PCoA1,
            y = PCoA2,
            color = .data[[GROUP_COL]],
            shape = .data[[BATCH_COL]]
        )
    ) +
        geom_point(
            size = 3,
            alpha = 0.85
        ) +
        theme_bw(base_size = 13) +
        labs(
            title = title_text,
            x = paste0(
                "PCoA1 (",
                round(variance[1], 2),
                "%)"
            ),
            y = paste0(
                "PCoA2 (",
                round(variance[2], 2),
                "%)"
            ),
            color = "Group",
            shape = "Batch"
        ) +
        theme(
            plot.title = element_text(
                hjust = 0.5,
                face = "bold"
            )
        )

    # 10. Save plot
    ggsave(
        filename,
        plot = p,
        width = 8,
        height = 6
    )

    # 11. Save coordinates
    write.table(
        coords,
        sub("\\.pdf$", ".tsv", filename),
        sep = "\t",
        quote = FALSE,
        row.names = FALSE
    )

    return(d)
}


message("\nGenerating PCoA plots...")

d_before <- plot_pcoa(
    x,
    meta,
    file.path(OUTDIR, "04_PCoA_before.pdf"),
    "Before batch correction"
)

d_after <- plot_pcoa(
    x_adj,
    meta,
    file.path(OUTDIR, "05_PCoA_after.pdf"),
    "After MMUPHin batch correction"
)

############################
# 11. PERMANOVA evaluation
############################

run_permanova <- function(distance, metadata,
                          output_file) {

    # Test batch and group while accounting
    # for the other variable.
    formula <- as.formula(
        paste(
            "distance ~",
            GROUP_COL,
            "+",
            BATCH_COL
        )
    )

    set.seed(123)

    result <- vegan::adonis2(
        formula,
        data = metadata,
        permutations = 999,
        by = "margin"
    )

    capture.output(
        print(result),
        file = output_file
    )

    return(result)
}

message("\nEvaluating PERMANOVA...")

perm_before <- run_permanova(
    d_before,
    meta,
    file.path(
        OUTDIR,
        "06_PERMANOVA_before.txt"
    )
)

perm_after <- run_permanova(
    d_after,
    meta,
    file.path(
        OUTDIR,
        "07_PERMANOVA_after.txt"
    )
)

############################
# 12. Summary
############################

summary_file <- file.path(
    OUTDIR,
    "11_summary.txt"
)

sink(summary_file)

cat("MMUPHin batch correction summary\n")
cat("================================\n\n")

cat("Input type:", INPUT_TYPE, "\n")
cat("Number of samples:", ncol(x), "\n")
cat("Number of features:", nrow(x), "\n")
cat("Number of batches:",
    nlevels(meta[[BATCH_COL]]), "\n")

cat("\nBatch distribution:\n")
print(table(meta[[BATCH_COL]]))

cat("\nGroup distribution:\n")
print(table(meta[[GROUP_COL]]))

cat("\nPERMANOVA before correction:\n")
print(perm_before)

cat("\nPERMANOVA after correction:\n")
print(perm_after)

sink()

message("\n================================")
message("MMUPHin analysis completed!")
message("Output directory: ", OUTDIR)
message("================================")

