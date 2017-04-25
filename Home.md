# Machine learning lab with real data

## Download Anaconda

# Downloading Anaconda
Anaconda is a Python distribution that comes with many more packages than the regular Python
distribution you downloaded when you were in CS141.  

1. Go to http://www.continuum.io/downloads.
2. Download the Python 3.5 version of Anaconda.  For Windows, you probably want the 64-bit version.  For Mac, you probably want the graphical installer.
3. Install Anaconda. If you see any kind of message about adding Anaconda do your PATH, do it.  Do not panic if you don't see the message; it only shows up in certain situations.
4. Get to a command line: 
 * **On Windows**, go to the Start Menu, look under the Anaconda section and choose "Anaconda Prompt."  At the command line, type `python --version`.  You should see the version of Python you have.
 * **On Mac**, from the Applications folder on the dock, choose "Terminal." At the command line, type `python --version`.  You should see the version of Python you have.
6. If this all works, you may proceed to the next section.

# Testing Spyder

Spyder is an IDE that is more sophisticated than IDLE, which is the IDE you probably used in CS141.  

 1. **On Windows**, from the Start Menu, choose Anaconda, then Spyder.
 2. **On Mac**, from the Applications menu on the dock, choose "Navigator."  From the screen that appears, find the icon for Spyder and choose "Launch."
 3. Spyder should open.
 4. Choose File > New file...
 5. Delete all the sample text that appears in the file.
 6. Type in a simple hello world program:

```python
print("Hello world!")
```

7. Save the file (File > Save) somewhere.
7. Press F5 to run, or choose Run > Run File (just like IDLE).
8. You should see the output in the IPython console in the bottom right area.