#!/bin/zsh
# calibrate -> hybrid -> paired benchmark for one reference condition, logs in ../results/logs/
cond=$1
export OMP_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
cd "$(dirname "$0")"
for step in calibrate hybrid plan; do
  python $step.py $cond > ../results/logs/${step}_$cond.log 2>&1
  rc=$?
  echo "EXIT $rc" >> ../results/logs/${step}_$cond.log
  echo "chain $cond: $step exit $rc"
  [ $rc -ne 0 ] && exit $rc
done
