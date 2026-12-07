#!/bin/bash
# waits until the peer publishes a new fused cloud (current != 2dgs_15000_out), then segments/measures/publishes it as "final"
cd /scratch/htc/skhawari/medtech_or
bash work/seg_measure_publish.sh 2dgs15k > work/smp_2dgs15k.log 2>&1
for i in $(seq 1 240); do
  C=$(basename "$(readlink -f work/demo_geom/current)")
  if [ "$C" != "2dgs_15000_out" ] && [ -s work/demo_geom/current/dataset_frame/room_pointcloud.ply ] && [ -s work/demo_geom/current/geometry_info.json ]; then
    sleep 20; echo "new geometry: $C"; bash work/seg_measure_publish.sh final > work/smp_final.log 2>&1; echo "final done: $(tail -1 work/smp_final.log)"; exit 0
  fi
  sleep 15
done
echo "timeout waiting for new geometry"
