#!/bin/bash
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1
(python3 gen_sw.py 800 sw_tr1.npz 1101 > gen1.log 2>&1; python3 gen_sw.py 80 sw_test_clean.npz 1201 > gen_t.log 2>&1) &
(python3 gen_sw.py 800 sw_tr2.npz 1102 > gen2.log 2>&1) &
wait
python3 build_sets_sw.py > build.log 2>&1
(python3 train_generic.py sw_train.npz 320 main sw_unet.pt 0 > train_main.log 2>&1) &
(python3 train_generic.py sw_train.npz 320 noskip sw_unet_noskip.pt 0 > train_noskip.log 2>&1) &
wait
OMP_NUM_THREADS=1 python3 run_classical_sw.py > classical.log 2>&1
echo ALLDONE > pipeline.done
