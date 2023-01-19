echo "user name, added lines,removed lines, total lines " >1.txt
git log --format='%aN' | sort -u | while read name; do echo -en "$name\t"; git log --author="$name" --pretty=tformat: --numstat | awk '{ add += $1; subs += $2; loc += $1 - $2 } END { printf " ,%d,  %d, %d \n", add, subs, loc }' -; done >> 1.txt

echo "commit number" >2.txt
git log --pretty='%aN' | sort | uniq -c | sort -k1 -n -r | sed 's/[^0-9]//g' >>2.txt

paste -d, 1.txt 2.txt > git_summary.csv
paste -d, 1.txt 2.txt
rm 1.txt 2.txt
