# shear-strain-tracker
A strain tracker for shear-testing (of metallic materials).

 NOTE:
 The general/manual CLI below is kept from the original tracker version,
 but the active command-line interface is the batch shear-strain CLI later
 in this file. When the script is run directly, the final main() function
 at the bottom is the one that executes. 
 This program also takes away the first part of the image sequence, since nothing happens in the inital part of the test (before the         machine actually starts doing the test) This is just to remove inital rows of 0 strain (there is probably also noise in this region which   would impact results). 
