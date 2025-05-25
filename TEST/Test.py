import tkinter as tk
from tkinter import filedialog
from tkinter import *
from PIL import ImageTk, Image

# Window creation
window = tk.Tk()
window.title("IMDB Reviewer")
window.geometry("1000x600")
window.configure(background='#1f2833')  # Dark background

#Root window Icon change
icon = tk.PhotoImage(file=r'C:\Users\LEADS\Documents\Scripts\Python_Scripts\AI\ML\TEST\imdb.png')
window.iconphoto(False, icon)

# Load IMDB logo
logo_path = 'imdb_logo.png'  # Place your logo file in the same directory
try:
    logo_img = Image.open(logo_path)
    logo_img = logo_img.resize((150, 75), Image.ANTIALIAS)
    logo = ImageTk.PhotoImage(logo_img)
    logo_label = Label(window, image=logo, bg='#1f2833')
    logo_label.image = logo
    logo_label.grid(row=0, column=0, padx=20, pady=20, sticky='w')
except Exception as e:
    print(f"Error loading logo: {e}")

# Heading frame
header_frame = Frame(window, bg='#0b0c10', pady=10)
header_frame.grid(row=0, column=1, columnspan=3, sticky='ew', padx=20)

heading = Label(header_frame, text="IMDB Reviewer", font=('Helvetica', 26, 'bold'), bg='#0b0c10', fg='#c5c6c7')
heading.pack()

# Input section
input_frame = LabelFrame(window, text="Enter Your Review", bg='#1f2833', fg='#66fcf1', font=('Helvetica', 16, 'bold'), padx=10, pady=10)
input_frame.grid(row=1, column=0, columnspan=2, padx=20, pady=20, sticky='nsew')

input_text = Text(input_frame, height=8, width=60, font=('Arial', 12), bg='#0b0c10', fg='#c5c6c7', insertbackground='white')
input_text.pack(fill='both', expand=True)

# Output section
output_frame = LabelFrame(window, text="Analysis Output", bg='#1f2833', fg='#66fcf1', font=('Helvetica', 16, 'bold'), padx=10, pady=10)
output_frame.grid(row=1, column=2, columnspan=2, padx=20, pady=20, sticky='nsew')

output_text = Text(output_frame, height=8, width=60, font=('Arial', 12), bg='#0b0c10', fg='#c5c6c7')
output_text.pack(fill='both', expand=True)

# Button frame
button_frame = Frame(window, bg='#1f2833')
button_frame.grid(row=2, column=0, columnspan=4, pady=20)

analyze_button = Button(button_frame, text="Analyze Review", command=lambda: output_text.insert(END, "[Analysis goes here]"), font=('Helvetica', 14, 'bold'), bg='#45a29e', fg='white', activebackground='#66fcf1', padx=20, pady=10)
analyze_button.pack(side='left', padx=20)

clear_button = Button(button_frame, text="Clear All", command=lambda: (input_text.delete('1.0', END), output_text.delete('1.0', END)), font=('Helvetica', 14, 'bold'), bg='#c3073f', fg='white', activebackground='#e84545', padx=20, pady=10)
clear_button.pack(side='left', padx=20)

exit_button = Button(button_frame, text="Exit", command=window.destroy, font=('Helvetica', 14, 'bold'), bg='#1f2833', fg='#c5c6c7', activebackground='#0b0c10', padx=20, pady=10)
exit_button.pack(side='left', padx=20)

# Make grid cells expand
window.grid_rowconfigure(1, weight=1)
window.grid_columnconfigure((0,1,2,3), weight=1)

window.mainloop()
