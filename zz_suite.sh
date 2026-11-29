cat /proc/loadavg 2>/dev/null || uptime
BATCHPLAN_REQUIRE_GPU=1 cargo test --release --features lerobot 2>&1 | grep -E "^test result|FAILED|failed|panicked|^error" | awk '/test result/{p+=$4; f+=$6} !/test result/{print} END{print "passed",p,"failed",f}'
echo done
