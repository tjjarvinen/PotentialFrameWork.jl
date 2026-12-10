/* Benchmark-only Linux perf_event group for the calling thread, userspace only. */
#include <errno.h>
#include <linux/perf_event.h>
#include <stdint.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

static void close_group(int fds[3], int count)
{
    while (count > 0) {
        close(fds[--count]);
    }
}

int mace_perf_open(int fds[3])
{
    const uint64_t events[] = {PERF_COUNT_HW_CPU_CYCLES, PERF_COUNT_HW_INSTRUCTIONS,
                               PERF_COUNT_HW_CACHE_MISSES};
    for (int i = 0; i < 3; i++) {
        struct perf_event_attr attr = {
            .type = PERF_TYPE_HARDWARE,
            .size = sizeof(attr),
            .config = events[i],
            .disabled = (i == 0),
            .exclude_kernel = 1,
            .exclude_hv = 1,
            .read_format = PERF_FORMAT_GROUP | PERF_FORMAT_TOTAL_TIME_ENABLED |
                           PERF_FORMAT_TOTAL_TIME_RUNNING
        };
        fds[i] = syscall(SYS_perf_event_open, &attr, 0, -1, i == 0 ? -1 : fds[0], 0);
        if (fds[i] < 0) {
            int error = errno;
            close_group(fds, i);
            return error;
        }
    }
    if (ioctl(fds[0], PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP) < 0) {
        int error = errno;
        close_group(fds, 3);
        return error;
    }
    return 0;
}

int mace_perf_read(int fds[3], uint64_t values[6])
{
    int error = 0;
    if (ioctl(fds[0], PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP) < 0 ||
        read(fds[0], values, 6 * sizeof(*values)) < 0) {
        error = errno;
    } else if (values[0] != 3 || values[2] == 0) {
        error = ENODATA;
    }
    close_group(fds, 3);
    return error;
}
