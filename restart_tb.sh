PID=$(pgrep tensorboard)
[ ! -z $PID ] && echo "Found Tensorboard process. Killing ... " && kill -9 $PID
[ "$1" == "-h" ] && echo "$ bash $0 [-d CUSTOM DIRECTORY / DEFAULTS TO ./expts]" && exit 0
DIR="expts/"
[ "$1" == "-d" ] && [ ! -z "$2" ] && shift && DIR="$1"
[ ! -d $DIR ] && echo "${DIR} directory not present" && exit 1
echo "Choosing Logdir: $(realpath $DIR)"
tensorboard --host 0.0.0.0 --port 6006 --logdir $DIR &> tb.log &

echo "[$!] TB Logs: $(realpath tb.log)"
IP=$(curl -s https://ipinfo.io/ip)
PORT=6006
echo "TB (Global) Hosted at: http://$IP:$PORT"
echo "TB (Locall) Hosted at: http://127.0.0.1:$PORT"
