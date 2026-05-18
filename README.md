# shear-strain-tracker
A strain tracker for shear-testing (of metallic materials).

 NOTE:
 In this program there are a lot of functions that are not called on. They are remains of when the program was built so that you would       manually click two points. They should not inpact performance.   
 This program takes away the first part of the image sequence, since nothing happens in the inital part of the test (before the              machine actually starts doing the test) This is just to remove inital rows of 0 strain (there is probably also noise in this region which   would impact results). The program is also set up so that it only uses the first 300 pictures of the sequence, since that was the data      usuable to our project.
