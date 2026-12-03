#ifndef SP_SLAM3_GLOBAL_DEFINATION_H_
#define SP_SLAM3_GLOBAL_DEFINATION_H_

#include <climits>
#include <cstdlib>
#include <string>
#include <unistd.h>

// 仿 duck_orbslam3 的 global_defination:模型/词袋/配置统一按 WORK_SPACE_PATH
// 解析,与进程当前工作目录无关(CLion 直接运行也能找到 superpoint.pt 等)。
// 解析顺序:SP_SLAM3_PATH 环境变量强制覆盖 → /proc/self/exe 反推仓库根
// (可执行文件在 <root>/Examples/<sensor>/ 下)→ 回退烤入的源码路径。
inline std::string WorkspacePath() {
    if (const char *env = std::getenv("SP_SLAM3_PATH"); env && *env) return env;
    char buf[PATH_MAX];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        const std::string exe(buf);
        const auto pos = exe.rfind("/Examples/");
        if (pos != std::string::npos) return exe.substr(0, pos);
    }
    return "/home/legion/ws/SP_SLAM3";
}
const std::string WORK_SPACE_PATH = WorkspacePath();

#endif // SP_SLAM3_GLOBAL_DEFINATION_H_
