#!/bin/zsh
# Run "script:cond[:flag]" steps one after another; logs in ../results/logs/<script>_<cond>[_flag].log
export OMP_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
cd "$(dirname "$0")"
for s in "$@"; do
  parts=(${(s/:/)s}); script=${parts[1]}; cond=${parts[2]}; flag=${parts[3]}
  log=../results/logs/${script}_${cond}${flag:+_${flag#--}}.log
  python $script.py $cond ${flag:+$flag} > $log 2>&1
  rc=$?; echo "EXIT $rc" >> $log; echo "step $s exit $rc"
  [ $rc -ne 0 ] && exit $rc
done
