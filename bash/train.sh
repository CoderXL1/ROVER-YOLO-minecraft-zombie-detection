# 进入用户主目录下的 vision_yolo 项目目录
cd ~/vision_yolo
# 显示工作目录
pwd
# 以长格式列出 dataset/images/train。-l 显示权限、owner、大小和修改时间，-a 包含隐藏项目，-h 输出 human-readable 大小统计
ls -lah dataset/images/train
# 在 dataset/images 下递归查找名称匹配 *.jpg 的条目，引号防止 shell 提前展开通配符，管道 | 把输出交给 wc -l 按行计数。结果为 .jpg 文件数量
find dataset/images -name "*.jpg" | wc -l

# 创建 runs/logs 和 backup 两个目录，-p 会补建缺少的父目录，目录已存在时也可以执行
mkdir -p runs/logs backup
# 把 dataset/data.yaml 复制到 backup/data_backup.yaml
cp dataset/data.yaml backup/data_backup.yaml
# 将 data_backup.yaml 从 backup 移到 runs/logs/，保留文件名不变
mv backup/data_backup.yaml runs/logs/
# 删除 runs/logs/data_backup.yaml
rm runs/logs/data_backup.yaml

# 给 scripts/train.sh 添加执行权限
chmod +x scripts/train.sh
# 从当前目录执行训练脚本，用 > 将输出重定向到 train.log（存在则覆盖，不存在则创建），2>&1 把 stderr 重定向到 stdout，即报错也进入 train.log
./scripts/train.sh > runs/logs/train.log 2>&1
# 输出 train.log 最后 20 行
tail -n 20 runs/logs/train.log
# 显示 train.log 的末尾，并持续跟踪其新增内容
tail -f runs/logs/train.log
# 在 train.log 中查找包含 "error" 的行，-n 同时显示行号。默认区分大小写。
grep -n "error" runs/logs/train.log
# 将 train finished 追加到 train.log 末尾。>> 当文件存在时会追加到末尾，不存在时则创建文件。
echo "train finished" >> runs/logs/train.log

# 列出各用户的进程，用 grep 筛出包含 "python" 的行
ps aux | grep python
# 向进程号 PID=12345 的进程发送 SIGTERM 请求其退出
kill 12345
