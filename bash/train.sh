# 作业中的 Bash 阅读练习。下列命令按顺序展示目录操作、日志排查和结束进程。请勿整段执行。

# 进入当前用户主目录下的 vision_yolo 项目目录。~ 由 shell 展开为当前用户的主目录。
cd ~/vision_yolo
# 显示当前工作目录的绝对路径，确认后续相对路径的起点。
pwd
# 以长格式列出训练集图片目录的条目。-l 显示权限、属主、大小和修改时间，-a 包含隐藏项，-h 让大小按易读单位显示。
ls -lah dataset/images/train
# 在 dataset/images 下递归查找名称匹配 *.jpg 的条目。引号防止 shell 提前展开通配符，管道 | 把输出交给 wc -l 按行计数。
find dataset/images -name "*.jpg" | wc -l

# 创建 runs/logs 和 backup 两个目录。-p 会补建缺少的父目录，目录已存在时也可以执行。
mkdir -p runs/logs backup
# 把数据集配置 dataset/data.yaml 复制到 backup/data_backup.yaml。
cp dataset/data.yaml backup/data_backup.yaml
# 将备份文件从 backup 移到 runs/logs/，保留 data_backup.yaml 文件名。
mv backup/data_backup.yaml runs/logs/
# 删除刚移入日志目录的 runs/logs/data_backup.yaml。
rm runs/logs/data_backup.yaml

# 给 scripts/train.sh 添加执行权限，这条命令只修改权限。
chmod +x scripts/train.sh
# 从当前目录执行训练脚本。> 新建或覆盖日志并接收标准输出，2>&1 再把标准错误重定向到标准输出的同一目的地。
./scripts/train.sh > runs/logs/train.log 2>&1
# 输出训练日志末尾 20 行，查看最近的记录。
tail -n 20 runs/logs/train.log
# 显示训练日志的末尾并持续输出新增行。按 Ctrl+C 结束跟踪后可继续执行后面的命令。
tail -f runs/logs/train.log
# 在训练日志中查找包含小写 error 的行，-n 同时显示行号，默认区分大小写。
grep -n "error" runs/logs/train.log
# 将 train finished 追加到训练日志末尾。>> 保留原内容，必要时会创建文件。
echo "train finished" >> runs/logs/train.log

# 列出各用户的进程（包括无控制终端的进程），以含用户、PID 等字段的格式显示；管道将列表交给 grep 筛出包含 python 的行，也可能匹配 grep 自身。
ps aux | grep python
# 向进程号 PID 为 12345 的进程发送默认的 SIGTERM 请求其退出。12345 是示例编号，使用前必须核对实际进程。
kill 12345
