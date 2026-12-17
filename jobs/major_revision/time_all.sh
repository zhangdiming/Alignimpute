#!/bin/bash
conda activate alignimpute
O=results/r1/time_all; J=time_all.txt; mkdir -p logs/r1/time_all; rm -f $J
T="OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8"; T1="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1"
H="--tau 0.1 --lam-proto 2 --lam-rec 0 --nbr-gamma 50 --no-std"; ACT="conda activate"
job() { printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" >> $J; }
short() { r=$1; D=$O/rep$r; mkdir -p $D
  for g in pbmc_mimitou bmmc_site1 tcga_pancan cortex_stage2_no3c cortex_stage2 tcga_legacy9; do X="--data data/$g.npz"; K="--configs natural --seeds 0 --no-std"
    job Diag $g $r "$T python -m alignimpute.graph_diag $X --topology natural --no-std --out $D/Diag_$g.jsonl"
    job PCAcat $g $r "$T python -m alignimpute.linsync $X --topologies natural --seeds 0 --methods PCAcat --no-std --no-whiten --out $D/PCAcat_$g.jsonl"
    job L1 $g $r "$T python -m alignimpute.linsync $X --topologies natural --seeds 0 --methods L1 --no-std --no-whiten --out $D/L1_$g.jsonl"
    job Kimp $g $r "$T python -W ignore -m alignimpute.r18_kimp $X $K --out $D/Kimp_$g.jsonl"
    job Kimpn $g $r "$T python -W ignore -m alignimpute.r18_kimp --normalised $X $K --out $D/Kimpn_$g.jsonl"
    job LRimp $g $r "$T LR_SOLVER=warm LR_DEVICE=cuda python -W ignore -m alignimpute.r18_kimp --method lowrank $X $K --out $D/LRimp_$g.jsonl"
    job LRimpn $g $r "$T LR_SOLVER=warm LR_DEVICE=cuda python -W ignore -m alignimpute.r18_kimp --method lowrank --normalised $X $K --out $D/LRimpn_$g.jsonl"
    for v in A C ALw Aimp; do job $v $g $r "$T python -m alignimpute.p0_handwritten $X --topologies natural --seeds 0 --variants $v $H --tag time_all --out $D/${v}_$g.jsonl"; done
    S=$D/stabmap_$g
    job StabMap $g $r "$T python -m alignimpute.stabmap_eval prep $X --far 0 1 --out $S && $ACT stabmap && $T Rscript alignimpute/stabmap_run.R $S all noscale && $ACT alignimpute && $T python -m alignimpute.stabmap_eval score $X --far 0 1 --dir $S --tag all_noscale --kmeans-seeds 1 --posts l2 --out $D/StabMap_$g.jsonl"
  done; }
long() { for g in "$@"; do
    for m in recformer:RecFormer freecsl:FreeCSL dvimc:DVIMC ghicmc:GHICMC; do
      job ${m##*:} $g 1 "$T python baselines/${m%%:*}_adapter.py --datasets $g --seeds 0 --out $O/rep1/${m##*:}_$g.jsonl"; done
    case $g in cortex_stage2|cortex_stage2_no3c|tcga_legacy9)
      job Cwp $g 1 "$T1 python -m alignimpute.p0_handwritten --data data/$g.npz --topologies natural --seeds 0 --variants Cwp $H --tag time_all --out $O/rep1/Cwp_$g.jsonl";; esac; done; }
short 1; long pbmc_mimitou bmmc_site1 tcga_pancan; short 2; long cortex_stage2_no3c cortex_stage2 tcga_legacy9; short 3
wc -l $J
[ "$1" = list ] && exit
python -m alignimpute.time_run --jobs $J --out results/r1/time_all.jsonl > logs/r1/time_all.log 2>&1
echo DONE > logs/r1/time_all.done
