import re
import subprocess

def update_version_in_setup():
    # 读取 setup.py 文件
    with open('setup.py', 'r') as file:
        setup_content = file.read()

    # 使用正则表达式查找版本号
    version_pattern = r'version="(\d+\.\d+\.\d+)"'
    match = re.search(version_pattern, setup_content)
    
    if match:
        current_version = match.group(1)
        print(f"Current version: {current_version}")

        # 版本号+1
        version_parts = current_version.split('.')
        version_parts[-1] = str(int(version_parts[-1]) + 1)
        new_version = '.'.join(version_parts)
        print(f"New version: {new_version}")

        # 替换 setup.py 中的版本号
        new_setup_content = re.sub(version_pattern, f'version="{new_version}"', setup_content)

        # 写回 setup.py 文件
        with open('setup.py', 'w') as file:
            file.write(new_setup_content)

        # 提交更改并创建 Git 标签
        subprocess.run(['git', 'add', 'setup.py'])
        subprocess.run(['git', 'commit', '-m', f"Update version to {new_version}"])
        subprocess.run(['git', 'tag', f"v{new_version} "])
        subprocess.run(['git', 'push', '--tags'])
        print(f"Version {new_version} committed and tagged.")
    else:
        print("Version not found in setup.py")

if __name__ == "__main__":
    update_version_in_setup()