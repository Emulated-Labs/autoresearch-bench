# Maintenance release inventory

The suite packages its Go commands into an archive consumed by an offline installer. The administration executable was renamed without updating the component list. A correct inventory follows from updating the component definition, regenerating metadata, building the archive, and checking the installer and command behavior.
