# Linux Basics for HPC and Scientific Computing

## Table of Contents

1. [Introduction](#introduction)
2. [Essential Commands](#essential-commands)
3. [File Operations](#file-operations)
4. [Text Editor: Vim](#text-editor-vim)
5. [File Permissions](#file-permissions)
6. [Process Management](#process-management)
7. [HPC-Specific Commands](#hpc-specific-commands)
8. [Useful Tips and Tricks](#useful-tips-and-tricks)

---

## Introduction

Linux is the dominant operating system for high-performance computing (HPC) and scientific research. This guide covers essential commands for working on supercomputers and computational clusters.

### Why Linux for HPC?

- **Stability**: Can run for years without restart
- **Efficiency**: Minimal overhead, maximum performance
- **Scriptability**: Automate complex workflows
- **Open Source**: Free and customizable
- **SSH Access**: Remote access to powerful machines

---

## Essential Commands

### Navigation and Directory Listing

#### `pwd` - Print Working Directory
```bash
# Show current directory path
pwd
# Output: /home/username/projects
```

#### `ls` - List directory contents
```bash
# Basic listing
ls

# Long format with details
ls -l

# Show hidden files (start with .)
ls -a

# Long format + hidden files + human-readable sizes
ls -lah

# Sort by modification time (newest first)
ls -lt

# Sort by size
ls -lS

# Recursive listing
ls -R
```

**Understanding `ls -l` output**:
```
-rw-r--r-- 1 user group  4096 Nov 13 10:30 file.txt
│││││││││  │ │    │      │    │           └─ filename
│││││││││  │ │    │      │    └─ modification time
│││││││││  │ │    │      └─ size in bytes
│││││││││  │ │    └─ group
│││││││││  │ └─ owner
│││││││││  └─ number of hard links
││││││││└─ others permissions (read, read, none)
│││││└─ group permissions (read, none, none)
│││└─ owner permissions (read, write, none)
└─ file type (- = regular file, d = directory, l = link)
```

#### `ll` - Alias for `ls -l`
```bash
# Often predefined as alias
ll

# If not defined, create it:
alias ll='ls -lh'
```

#### `cd` - Change Directory
```bash
# Go to home directory
cd
cd ~

# Go to previous directory
cd -

# Go up one level
cd ..

# Go up two levels
cd ../..

# Go to absolute path
cd /home/user/project

# Go to relative path
cd project/data
```

### File Operations

#### `cp` - Copy files/directories
```bash
# Copy file
cp source.txt destination.txt

# Copy to directory
cp file.txt /path/to/directory/

# Copy multiple files
cp file1.txt file2.txt /destination/

# Copy directory recursively
cp -r source_dir/ destination_dir/

# Copy preserving attributes (permissions, timestamps)
cp -p file.txt backup.txt

# Interactive (ask before overwrite)
cp -i source.txt destination.txt

# Verbose (show what's being done)
cp -v source.txt destination.txt

# Backup existing files
cp --backup=numbered file.txt destination/
```

#### `mv` - Move/rename files
```bash
# Rename file
mv oldname.txt newname.txt

# Move file to directory
mv file.txt /path/to/directory/

# Move multiple files
mv file1.txt file2.txt /destination/

# Move directory
mv old_dir/ new_location/

# Interactive
mv -i source.txt destination.txt

# No clobber (don't overwrite)
mv -n source.txt destination.txt
```

#### `rm` - Remove files/directories
```bash
# Remove file
rm file.txt

# Remove multiple files
rm file1.txt file2.txt file3.txt

# Remove directory recursively (DANGEROUS!)
rm -r directory/

# Force remove (no confirmation, VERY DANGEROUS!)
rm -rf directory/

# Interactive (ask for each file)
rm -i file.txt

# Remove empty directory (safer)
rmdir empty_directory/

# Verbose
rm -v file.txt
```

**⚠️ WARNING**: `rm -rf` is irreversible! Be extremely careful.

#### `mkdir` - Make directories
```bash
# Create single directory
mkdir new_folder

# Create nested directories
mkdir -p path/to/nested/directory

# Create multiple directories
mkdir dir1 dir2 dir3

# Create with specific permissions
mkdir -m 755 new_folder

# Verbose
mkdir -v new_folder
```

#### `touch` - Create empty files or update timestamps
```bash
# Create empty file
touch newfile.txt

# Create multiple files
touch file1.txt file2.txt file3.txt

# Update timestamp of existing file
touch existing_file.txt

# Set specific timestamp
touch -t 202311131030 file.txt  # YYYYMMDDhhmm
```

### Viewing File Contents

#### `cat` - Concatenate and display files
```bash
# Display file content
cat file.txt

# Display multiple files
cat file1.txt file2.txt

# Number all lines
cat -n file.txt

# Number non-blank lines
cat -b file.txt

# Show tabs as ^I
cat -T file.txt

# Concatenate files into new file
cat file1.txt file2.txt > combined.txt

# Append to existing file
cat file1.txt >> existing.txt
```

#### `less` - View large files (pager)
```bash
# Open file for viewing
less large_file.txt

# Navigation:
#   Space/f  : page down
#   b        : page up
#   g        : go to beginning
#   G        : go to end
#   /pattern : search forward
#   ?pattern : search backward
#   n        : next match
#   N        : previous match
#   q        : quit

# Open multiple files
less file1.txt file2.txt
# :n - next file
# :p - previous file

# Display line numbers
less -N file.txt

# Don't wrap long lines
less -S file.txt
```

#### `head` - Display first lines
```bash
# First 10 lines (default)
head file.txt

# First N lines
head -n 20 file.txt
head -20 file.txt

# First N bytes
head -c 100 file.txt

# Multiple files
head file1.txt file2.txt
```

#### `tail` - Display last lines
```bash
# Last 10 lines (default)
tail file.txt

# Last N lines
tail -n 20 file.txt
tail -20 file.txt

# Follow file (watch for new lines) - great for logs!
tail -f logfile.txt

# Follow with retry (keep trying if file doesn't exist)
tail -F logfile.txt

# Show last N lines and follow
tail -n 50 -f output.log
```

**Common use**: Monitor LAMMPS/VASP output:
```bash
tail -f lammps.log
tail -f OUTCAR
```

---

## Text Editor: Vim

### Why Vim?

- Available on virtually all Linux systems
- Works over SSH without graphical interface
- Powerful once you learn it
- Essential for HPC work

### Vim Modes

1. **Normal Mode**: Navigation and commands (default)
2. **Insert Mode**: Text editing
3. **Visual Mode**: Text selection
4. **Command Mode**: Execute commands

### Basic Vim Commands

#### Starting Vim
```bash
# Open file (create if doesn't exist)
vim filename.txt

# Open at specific line
vim +10 filename.txt

# Open multiple files
vim file1.txt file2.txt

# Read-only mode
vim -R filename.txt
view filename.txt
```

#### Basic Operations

**Entering Insert Mode** (from Normal mode):
- `i` : Insert before cursor
- `a` : Insert after cursor
- `I` : Insert at beginning of line
- `A` : Insert at end of line
- `o` : Open new line below
- `O` : Open new line above

**Return to Normal Mode**:
- `ESC` : Exit insert mode

**Saving and Quitting** (in Normal mode, type colon first):
- `:w` : Save (write)
- `:q` : Quit
- `:wq` : Save and quit
- `:x` : Save and quit (only if changes made)
- `:q!` : Quit without saving
- `ZZ` : Save and quit (no colon needed)

#### Navigation (Normal Mode)

**Basic Movement**:
- `h` : Left
- `j` : Down
- `k` : Up
- `l` : Right

**Word Movement**:
- `w` : Next word
- `b` : Previous word
- `e` : End of word

**Line Movement**:
- `0` : Beginning of line
- `^` : First non-blank character
- `$` : End of line
- `gg` : First line of file
- `G` : Last line of file
- `10G` : Go to line 10

**Screen Movement**:
- `Ctrl+f` : Page down
- `Ctrl+b` : Page up
- `Ctrl+d` : Half page down
- `Ctrl+u` : Half page up

#### Editing (Normal Mode)

**Deleting**:
- `x` : Delete character under cursor
- `dw` : Delete word
- `dd` : Delete line
- `d$` : Delete to end of line
- `d0` : Delete to beginning of line
- `5dd` : Delete 5 lines

**Copying (Yanking)**:
- `yy` : Copy line
- `yw` : Copy word
- `y$` : Copy to end of line
- `5yy` : Copy 5 lines

**Pasting**:
- `p` : Paste after cursor/line
- `P` : Paste before cursor/line

**Undo/Redo**:
- `u` : Undo
- `Ctrl+r` : Redo

**Find and Replace**:
- `/pattern` : Search forward
- `?pattern` : Search backward
- `n` : Next match
- `N` : Previous match
- `:s/old/new/` : Replace first occurrence in line
- `:s/old/new/g` : Replace all in line
- `:%s/old/new/g` : Replace all in file
- `:%s/old/new/gc` : Replace all with confirmation

#### Visual Mode

- `v` : Character-wise visual mode
- `V` : Line-wise visual mode
- `Ctrl+v` : Block visual mode

In visual mode:
- Move cursor to select text
- `d` : Delete selection
- `y` : Copy selection
- `>` : Indent right
- `<` : Indent left

#### Multiple Files

- `:e filename` : Edit another file
- `:n` : Next file
- `:prev` : Previous file
- `:ls` : List buffers
- `:b N` : Switch to buffer N
- `:split filename` : Horizontal split
- `:vsplit filename` : Vertical split
- `Ctrl+w w` : Switch between splits

### Vim Configuration

Create `~/.vimrc`:
```vim
" Enable syntax highlighting
syntax on

" Show line numbers
set number

" Show relative line numbers
set relativenumber

" Auto-indent
set autoindent
set smartindent

" Tab settings
set tabstop=4
set shiftwidth=4
set expandtab

" Search highlighting
set hlsearch
set incsearch

" Show matching brackets
set showmatch

" Enable mouse
set mouse=a

" Color scheme
colorscheme desert
```

---

## File Permissions

### Understanding Permissions

```
-rwxr-xr-- 1 user group 4096 Nov 13 file.txt
 │││││││││
 │││││││└└ others: r-- (read only)
 │││└└└─ group: r-x (read, execute)
 └└└─ owner: rwx (read, write, execute)
```

**Permission Values**:
- `r` (read) = 4
- `w` (write) = 2
- `x` (execute) = 1

**Common Permissions**:
- `644` : rw-r--r-- (file, owner can write)
- `755` : rwxr-xr-x (executable, owner can write)
- `700` : rwx------ (private to owner)
- `666` : rw-rw-rw- (all can read/write)
- `777` : rwxrwxrwx (all permissions - usually bad!)

### `chmod` - Change Permissions

```bash
# Numeric mode
chmod 755 script.sh
chmod 644 data.txt

# Symbolic mode
chmod +x script.sh          # Add execute for all
chmod u+x script.sh         # Add execute for user
chmod g-w file.txt          # Remove write for group
chmod o-r file.txt          # Remove read for others
chmod a+r file.txt          # Add read for all

# Recursive
chmod -R 755 directory/
```

### `chown` - Change Owner

```bash
# Change owner
chown newuser file.txt

# Change owner and group
chown newuser:newgroup file.txt

# Change only group
chown :newgroup file.txt

# Recursive
chown -R user:group directory/
```

---

## Process Management

### Viewing Processes

#### `ps` - Process status
```bash
# User's processes
ps

# All processes (full)
ps aux

# Process tree
ps auxf

# Filter by name
ps aux | grep python
```

#### `top` - Interactive process viewer
```bash
# Launch top
top

# Commands in top:
#   k : kill process
#   r : renice (change priority)
#   M : sort by memory
#   P : sort by CPU
#   q : quit

# Show specific user
top -u username

# Better alternative: htop (if installed)
htop
```

### Managing Processes

#### Background and Foreground
```bash
# Run in background
command &

# Example
python script.py &

# Send current process to background
Ctrl+Z    # Stop process
bg        # Resume in background

# Bring to foreground
fg

# List background jobs
jobs

# Bring specific job to foreground
fg %1
```

#### `nohup` - Run process immune to hangups
```bash
# Run process that continues after logout
nohup python long_script.py &

# Output goes to nohup.out by default
nohup python script.py > output.log 2>&1 &
```

#### `kill` - Terminate processes
```bash
# Graceful termination
kill PID

# Force kill
kill -9 PID
kill -KILL PID

# Kill by name
killall python
pkill -f "python script.py"

# Kill all user's processes (careful!)
pkill -u username
```

---

## HPC-Specific Commands

### Job Schedulers

Most HPC systems use job schedulers. Common ones:

#### SLURM
```bash
# Submit job
sbatch job_script.sh

# Check job status
squeue -u $USER

# Cancel job
scancel JOBID

# Job info
scontrol show job JOBID

# Node info
sinfo
```

Example SLURM script:
```bash
#!/bin/bash
#SBATCH --job-name=my_simulation
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --time=24:00:00
#SBATCH --output=output_%j.log

module load vasp
mpirun -np 24 vasp_std
```

#### PBS/Torque
```bash
# Submit job
qsub job_script.pbs

# Check status
qstat -u $USER

# Cancel job
qdel JOBID

# Node info
pbsnodes
```

#### LSF
```bash
# Submit job
bsub < job_script.sh

# Check status
bjobs

# Cancel job
bkill JOBID
```

### Module System

Many HPC systems use environment modules:

```bash
# List available modules
module avail

# Search for module
module avail vasp
module avail python

# Load module
module load vasp/6.3.0
module load python/3.10

# List loaded modules
module list

# Unload module
module unload vasp

# Unload all
module purge

# Show module details
module show vasp/6.3.0

# Save module collection
module save my_environment

# Restore collection
module restore my_environment
```

---

## Useful Tips and Tricks

### Command History

```bash
# Show history
history

# Search history interactively
Ctrl+R

# Repeat last command
!!

# Repeat command N
!N

# Repeat last command starting with 'git'
!git

# Repeat last argument
!$

# Example: mkdir /long/path/to/directory
#          cd !$
```

### Wildcards and Globbing

```bash
# * matches any characters
ls *.txt
rm data_*.log

# ? matches single character
ls file?.txt

# [] matches character set
ls file[123].txt
ls [A-Z]*.txt

# {} brace expansion
cp file.txt{,.backup}  # cp file.txt file.txt.backup
mkdir project_{1,2,3}  # creates project_1, project_2, project_3
```

### Redirection and Pipes

```bash
# Redirect output to file (overwrite)
command > output.txt

# Redirect output to file (append)
command >> output.txt

# Redirect stderr to file
command 2> error.txt

# Redirect stdout and stderr to file
command > output.txt 2>&1
command &> output.txt  # shorter syntax

# Redirect stderr to stdout
command 2>&1

# Pipe output to another command
ls -l | grep ".txt"
cat file.txt | wc -l

# Tee: save and display
command | tee output.txt

# Tee with append
command | tee -a output.txt
```

### Finding Files

```bash
# Find files by name
find . -name "*.txt"

# Find files modified in last 7 days
find . -mtime -7

# Find files larger than 100MB
find . -size +100M

# Find and execute command
find . -name "*.log" -delete
find . -name "*.py" -exec wc -l {} \;

# Quick find (faster)
locate filename
```

### Searching in Files

```bash
# Search for pattern
grep "pattern" file.txt

# Case-insensitive
grep -i "pattern" file.txt

# Recursive search in directory
grep -r "pattern" directory/

# Show line numbers
grep -n "pattern" file.txt

# Count matches
grep -c "pattern" file.txt

# Invert match (lines NOT matching)
grep -v "pattern" file.txt

# Regular expressions
grep "^Start" file.txt    # lines starting with "Start"
grep "end$" file.txt      # lines ending with "end"
```

### Compression and Archives

```bash
# Create tar archive
tar -cvf archive.tar directory/

# Create compressed tar (gzip)
tar -czvf archive.tar.gz directory/

# Extract tar archive
tar -xvf archive.tar

# Extract compressed tar
tar -xzvf archive.tar.gz

# List contents
tar -tvf archive.tar

# Gzip compression
gzip file.txt         # creates file.txt.gz
gunzip file.txt.gz    # extracts to file.txt

# Zip
zip archive.zip file1.txt file2.txt
unzip archive.zip
```

### Disk Usage

```bash
# Disk usage of directory
du -sh directory/

# Disk usage of all subdirectories
du -h --max-depth=1

# Disk space on filesystems
df -h

# Find largest files
du -ah . | sort -rh | head -20
```

### Symbolic Links

```bash
# Create symbolic link
ln -s /path/to/original linkname

# Create hard link
ln /path/to/original linkname

# Check if link
ls -l linkname
file linkname

# Remove link
rm linkname
```

### Quick Tips for HPC

```bash
# Check CPU info
lscpu
cat /proc/cpuinfo

# Check memory
free -h

# Check GPU (if NVIDIA)
nvidia-smi

# Check loaded libraries
ldd executable

# Check which command is being used
which python
type python

# Create alias (add to ~/.bashrc for persistence)
alias ll='ls -lh'
alias rm='rm -i'  # always ask before delete
alias ..='cd ..'

# Environment variables
echo $HOME
echo $PATH
export MY_VAR="value"

# Add to PATH
export PATH=/new/path:$PATH
```

### Shell Scripting Basics

Example script (`run_simulations.sh`):
```bash
#!/bin/bash

# Variables
PROJECT_DIR="/home/user/project"
NUM_CORES=24

# Functions
function run_simulation() {
    local input=$1
    echo "Running simulation: $input"
    mpirun -np $NUM_CORES lmp -in $input
}

# Main
cd $PROJECT_DIR

for input_file in simulations/*.in; do
    run_simulation $input_file
done

echo "All simulations complete!"
```

Make executable and run:
```bash
chmod +x run_simulations.sh
./run_simulations.sh
```

---

## Practice Exercises

### Exercise 1: Basic Navigation
```bash
# 1. Print current directory
# 2. List all files including hidden
# 3. Create directory structure: project/data/raw
# 4. Navigate to raw directory
# 5. Create empty file: experiment1.dat
# 6. Go back to home directory
```

### Exercise 2: File Operations
```bash
# 1. Create three text files
# 2. Copy them to a new directory
# 3. Rename one of them
# 4. Delete one of them
# 5. Create backup of remaining files
```

### Exercise 3: Vim Practice
```bash
# 1. Create file with vim
# 2. Enter some text
# 3. Save and quit
# 4. Reopen and add more text
# 5. Search for a word
# 6. Replace all occurrences of a word
```

### Exercise 4: Finding and Processing
```bash
# 1. Find all .txt files in current directory tree
# 2. Count lines in each .txt file
# 3. Find files modified in last day
# 4. Create archive of all .txt files
```

---

## Common Pitfalls and Solutions

**Problem**: "Permission denied"
```bash
# Solution: Check permissions
ls -l filename
# Fix: Add execute permission
chmod +x script.sh
```

**Problem**: "No such file or directory"
```bash
# Solution: Check path and current directory
pwd
ls -l
# Use absolute path or navigate to correct directory
```

**Problem**: "Command not found"
```bash
# Solution: Module not loaded or not in PATH
module avail command_name
module load package_name
# Or check PATH
echo $PATH
```

**Problem**: Process won't die
```bash
# Solution: Use stronger kill signal
kill -9 PID
# Or kill all matching processes
pkill -9 -f process_name
```

---

## Summary

### Most Important Commands

1. **Navigation**: `pwd`, `cd`, `ls`
2. **Files**: `cp`, `mv`, `rm`, `mkdir`
3. **Viewing**: `cat`, `less`, `head`, `tail`
4. **Editing**: `vim`
5. **Processes**: `ps`, `top`, `kill`
6. **HPC**: `sbatch`, `squeue`, `module`

### Best Practices

1. **Always check before `rm -rf`** - It's irreversible!
2. **Use tab completion** - Save typing and avoid errors
3. **Use `less` for large files** - Don't `cat` huge files
4. **Learn vim basics** - Essential for remote work
5. **Use version control** - Git for your work
6. **Document your work** - Comments in scripts
7. **Test on small data first** - Before running on full dataset

### Next Steps

- Practice these commands daily
- Set up your `~/.bashrc` and `~/.vimrc`
- Learn shell scripting
- Explore HPC scheduler on your system
- Master vim or another terminal editor

---

## Resources

- **Linux Command Line**: The Linux Command Line by William Shotts (free online)
- **Vim**: `vimtutor` command (built-in tutorial)
- **Man Pages**: `man command` for any command
- **HPC**: Your institution's HPC documentation
- **Practice**: [OverTheWire Wargames](https://overthewire.org/) for challenges

Happy computing!
