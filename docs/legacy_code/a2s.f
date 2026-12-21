
	Program a2s			! Version of May 5, 2011
c Computes Doppler shift for TCfA RT32 telescope and
c FFT spectrum from 3-level autocorrelation function

c   Changes since version of 16 Jan 2008
c 2008Feb19 - corrected calculation of mean ACF of last 240 channels
c           - improved ACF correction function for TCfA device; now it
c           assumes unequal threshold levels: u2 = 1.09 u1, and depends
c           on the zero-lag correlation
c           - removed correction of 'faulty' channels
c           - Tsys values limited to 0 - 500 (>500 K set to 1000 K)
c           - any part of data file list may be preceded by path, e.g.
c           after "Path DirOH/" search turns to a directory "DirOH"
c           - precession suppressed for dates before Jan 10, 2008
c           - delta T table updated according to Astronom. Almanac 2008
c           - a # typed in front of the [outfile].DAT hushes most of
c           screen output; a * here is to rewrite all the spectra (plus
c           averaged spectra) in 4 columns to [outfile].txt (if the file
c           already exists its content gets overwritten)
c - restfreq is now chosen for each BBC (earlier was equal to that of BBC1)
c 2009Jul1/2 - delta T table updated according to Astronom. Almanac 2010
c           - output spectrum is now scaled with Tsys*1000
c pw 2010.01.06 - tsys is written to WYNIK.DAT as real number 
c               (not int(tsys) as before)
c 2010Mar30 - query "[+]filename with list of data" optionally (without +)
c           assumes earlier "-filename", which means f_LO - BW/4 
c           - output spectrum is now rotated to compensate for Doppler
c           shift (so that line is always in the channel 1024)
c 2011Apr24/May5 - spectrum is now rotated by fractional channel shifts
c           - delta T table updated till 2014 
c pw 2014.09.25 Tsys is not read from *.DAT files


	implicit real*8 (a-h,o-z)
	logical fpresent
      real*8 bw1(4),lo1(4),freq1(4),rest(4),restf(15),bbcfr(4),tsys1(4)
      real*8 freq1a(4),vline1(4),auto(0:4096+1,4),fft(16385)
      real*8 rMean(4),ACF0(4),V_sigma(4),fcBBC(4)
      character date3*5,date4*5,date6*10,month(12)*3,pol(4)*3
      character name*64,nazwa*32, sname*32,rec*80,outfile*34
      character*6 txt1,txt2,txt3,txt4,txt5,txt6,txt7,txt9,txt11,txt12
     & ,txt13,txt14,txt15,txt17,zn*1,znak*1,path*64

	data month/'Jan','Feb','Mar','Apr','May','Jun','Jul','Aug',
     & 'Sep','Oct','Nov','Dec'/,     NN/8192/,pi/3.1415926535898d0/
     &,     restf/1420.405751d0,1612.23101d0,1665.40184d0,1667.35903d0,
     & 1720.52998d0,6668.518d0,6030.747d0,6035.092d0,6049.084d0,
     &6016.746d0,4765.562d0,4592.976d0,4593.098d0,4829.664d0,2178.595d0/

	c=2.99792458d+5     	! speed of light [km/s]


	print*,' '
	print*,' '
	print*,'                     Program AutoFFT'
	print*,'           for TCfA AUTOCORRELATION SPECTROMETER'
	print*,' '
	print*,'       Corrects  4096 point autocorrelation function for'
	print*,'     each of 4 BBCs and computes corresponding FFT. Each'
	print*,'     spectrum has  4096 points  but,  due to the Hanning'
	print*,'     smoothing the frequency resolution is only BW/2048.'
	print*,'       This program calculates also expected location of'
	print*,'     line in the spectrum (velocity channel) using given'
	print*,"     source rest frequency, frequencies of LOs  and com-"
	print*,'     puted Doppler shift and rotates the line to channel'
	print*,'     no 1024.                     Version of May 5, 2011'
	print*,' '
	print*,' '

	print*,' '
5	print'(a,$)',' Type output [#&*]filename (max 30 characters)'//
     & ', e.g "#out" will omit screen info and write to the file'//
     & ' "out.dat" [sole ENTER means WYNIK.DAT]: '
c # = No screen output except of one line per input file
c & = Output file will contain full complex spectrum (power + both halfs)
c * = Additional file ('filename.txt') with 4 column table of spectra
	read(*,'(a)') outfile
	zn=outfile(1:1)
		if(zn.eq.'#'.or.zn.eq.'*'.or.zn.eq.'&')
     & outfile=outfile(2:34)
	if(outfile.eq.' ') outfile="WYNIK.DAT"
	do 6 i=1,34
	znak=outfile(i:i)
	if(znak.eq.' ') go to 3
	if(ichar(znak).gt.96.and.ichar(znak).lt.123)
     * outfile(i:i)=char(ichar(znak)-32) ! Lowercase letters are uppercased
6	continue
3	i=i-1
	if(outfile(i-3:i).eq.'.DAT') go to 4
	if(outfile(i:i).eq.'.') i=i-1
	i=min(i+4,34)
		outfile(i-3:i)='.DAT' 
4	lenOut=i
	inquire(file=outfile,exist=fpresent)
			if(fpresent) then
	print'(a,$)','  ...A file "'//outfile(1:lenOut-4)
     & //'" already exists! Overwrite? [Enter=Yes, a=Append]: '
	read(*,'(a)') znak
	if(znak.ne.' '.and.znak.ne.'a') go to 5
			endif
	if(znak.eq.'a') open(16,file=outfile,access='append')
	if(znak.ne.'a') open(16,file=outfile)

99	print'(a,$)', ' Type [+]filename with list of data'//
     & ' files [+ means f_LO+BW/4]: '
	read(*,*) nazwa
		if(nazwa(1:1).eq.'+'.or.nazwa(1:1).eq.'-') then
	  znak=nazwa(1:1)
	  nazwa=nazwa(2:32)
		else ! added 30 March 2010
	  znak='-'
		endif
	inquire(file=nazwa,exist=fpresent)
			if(.not.fpresent) then
	print'(a,$)',' A file "'//nazwa
     & //'" does not exist! Try again or CTRL-C.'
		go to 99
			endif

	write(*,'("Tsys 1 : ",$)')
        read(*,*) tsys1(1)

	write(*,'("Tsys 2 : ",$)')
        read(*,*) tsys1(2)

	write(*,'("Tsys 3 : ",$)')
        read(*,*) tsys1(3)

	write(*,'("Tsys 4 : ",$)')
        read(*,*) tsys1(4)

        open(1,file=nazwa,status='old')

        do 1333 iscan=1, 999999
990	read(1,"(A64)",END=9999) name
	if(name(1:1).eq.' ') go to 990

	len1=1
	if(name(1:5).eq.'Path ') len1=6
        do 11 len=len1,80
         if(name(len:len).eq.' ') goto 88
11      continue
88	len=len-1

		if(name(1:5).eq.'Path ') then
	path=name(6:len)
	lenp=len-5
c		if(name(len:len).ne.'\'.and.lenp.gt.0) then
c	lenp=lenp+1
c	path(lenp:lenp)='\'
c		endif
	go to 990
		endif

c      wczytuje zadane tsys dla BBC 1-4



	write(*,*) ' '
c	if(mod(iscan,10).eq.1)
	write(*,'(a,i4,a,T48,a)') ' Scan:',iscan,'.  Data file: '
     & //name(1:len),'Outfile: '//outfile(1:lenOut)
		if(lenp.gt.1) then
	open(10,file=path(1:lenp)//name(1:len),status='old')
		else
	open(10,file=name(1:len),status='old')
		endif


	read(10,*) txt1,dscan_s,sname

	read(10,'(a)') rec
	read(rec,*) txt3,rahh,ramm,rass,decdd,decmm,decss,epoch
	if(int(decdd).eq.0) then 		! in case of -0 degrees
		read(rec,*) txt3,rahh,ramm,rass,txt4
		if(txt4(1:1).ne.'-') go to 126
		decmm=-decmm
		decss=-decss	! in case both decdd & decmm are equal to 0
	endif

	
126	read(10,*) txt4,azdd,eldd1
	read(10,*) txt5,glondd,glatdd1
	read(10,*) txt6,iUThh,iUTmm,iUTss,lsthh,lstmm,lstss
	read(10,'(a)') rec
	read(rec,*) txt2,date1,date2,date3,date4,date5
	do 127 i=20,50
	if(rec(i:i).eq.':') go to 130
127	continue
	print*,'   Wrong time format in "DATE" record! Exciting.'
	stop
130	read(rec(i-2:80),'(a8,f10.0)') date6,date7

        read(10,*) txt7,freq1
        read(10,*) txt13,freq1a
        read(10,*) txt14,rest
        read(10,*) txt15,bbcfr
        read(10,*)              !txt8,a1,a2,a3,a4
        read(10,*) txt9,bw1
        read(10,*) txt12,pol
        read(10,*) txt11,vline1
        read(10,*) txt11,lo1

        read(10,*) txt17 !nie czyta Tsys
c        read(10,*) txt17, tsys1
           
          do 2 i=1,4		! to quieten the SLAP package
	if(tsys1(i).lt.0d0)   tsys1(i)=0
2	if(tsys1(i).gt.500d0) tsys1(i)=1000
        read(10,*)
        read(10,*)
        read(10,*)

c Modify the LO upon user's request
	if(znak.eq.'+') lo1(1)=lo1(1)+bw1(1)/4
	if(znak.eq.'-') lo1(1)=lo1(1)-bw1(1)/4

	if(zn.eq.'#') go to 27
        write(*,'(1x,a,f9.3,3a)') txt1,dscan_s," '",sname,"'"
        write(*,'(1x,a6,2i3,f7.3, 2i4,f8.3,f9.3)')
     & txt3,int(rahh),int(ramm),rass,int(decdd),int(decmm),decss,epoch
        write(*,128) txt4,azdd,eldd1
        write(*,128) txt5,glondd,glatdd1
      write(*,'(1x,a6,6i3)') txt6,iUThh,iUTmm,iUTss,lsthh,lstmm,lstss
        write(*,'(1x,a,i11,i4,2a,i3,a9,i5)') txt2,int(date1),int(date2)
     & ,' '//date3,date4(1:4),int(date5),' '//date6,int(date7)
        write(*,128) txt7,freq1
        write(*,128) txt13,freq1a
        write(*,128) txt14,rest
        write(*,128) txt11,lo1
        write(*,128) txt15,bbcfr
c        write(*,'(1x,a3,4i9)') txt8,int(a1),int(a2),int(a3),int(a4)
        write(*,128) txt9,bw1
        write(*,'(1x,a3,4(8x,a1))') txt12,pol
        write(*,128) 'VLSR  ',vline1
        write(*,128) txt17,Tsys1	!'Tsys  '
128	format(1x,a6,7(f9.3))

27	do 28 i=1,12
	if(date4.eq.month(i)) go to 29
28	continue
	i=6
	print*,'  Could not recognize month name! Assuming it is June'
	print*,'  Press Enter to continue...'
	read(*,*)
29	im=i	

1923	do 190 j=1,4
 	do 190 i=0,4096
 190	read(10,*) tsys, auto(i,j) 	! tsys stands here for a dummy 

	close(10)

cccccccc Compute the Doppler shift cccccccccccccccccccccc
c Julian Day at given UT
	DJ = JD(int(date7),im,int(date5),0) - .5d0
     &       + ((iUTss/60d0 + iUTmm)/60d0 + iUThh)/24d0
	rar0  = (rahh + ramm/60d0 + rass/3600d0)/12*pi
	decr0 = (dabs(decdd)+dabs(decmm)/60d0+dabs(decss)/36d2)/180*pi
	if(decdd.lt.0d0.or.decmm.lt.0d0.or.decss.lt.0d0) decr0=-decr0

c Find 'epoch' for precession and nutation
		if(int(Epoch*100).eq.195000) then
	   if(DJ.gt.2454476d0) then
	DJ0 = 2433282.42345905d0	! That is what B1950.0 means
	   else   ! Before Jan 10, 2008 our 'epoch' was fake and
	DJ0 = DJ  ! the coordinates already precessed to date
	Epoch = 2000 + (DJ0 - 2451545d0)/365.25d0
	   endif
		else
	DJ0 = JD(int(Epoch),1,1,0) - .5d0 + dmod(Epoch,1d0)*365.25d0
		endif
c Precess and nutate the equatorial coordinates (precessing over
c 50 years makes some 0.5 km/s difference in velocity)

	call PREnew(rar0,decr0,rarp,decrp,DJ0,DJ)
	call nutate(DJ,rarp,decrp,rar,decr)

c The following subroutine computes the Earth velocity that agrees
c with the JPL ephemeris within 0.0006 km/s (checked for 1990 - 2019)
	call VdRT32(dj, rar, decr, aLMST, Vsun, Vobs, Vdop)
c         Units:  d   rad  rad   rad    km/s  km/s  km/s
c Vdop is the quantity of interest - the projection of the location
c (RT32) velocity with respect to the LSR onto the source direction
cccccccccccccccccccccccccccccccccccccccccccccccccc

c Convert equatorial coordinates (RAr0,Decr0) given in radians from 
c any Julian epoch "Epoch" (e.g. 2001.526) into the galactic
c coordinates (gl,b) [radians], gl>=0. These are not used but just 
c written to the output file after conversion to degrees and minutes

	call Eq2Gal(RAr0,Decr0,Epoch,gl_rad,b_rad)
	glonddd= gl_rad*180/pi
	glonmm = nint(dmod(glonddd,1d0)*60)
	glatdd = b_rad*180/pi
	glatmm = nint(dmod(glatdd,1d0)*60)
	 if(int(glatdd).lt.0) glatmm = dabs(glatmm)

c Conversion to horizontal coordinates has similar purpose

 	call Eq2HorRT32(decr,aLMST-rarp,Alt,Az)
        azddd = az*180/pi
        azmm = mod(azddd,1d0)*60.
c         if(azdd.lt.0.and.azddd.ne.0d0) azmm = -azmm	! Az>0 (always)
        eldd = Alt*180/pi
        elmm = mod(eldd,1d0)*60.
         if(elmm.lt.0.and.eldd.ne.0d0) elmm = -elmm !never should happen

cc		if(klk.eq.5) then ! just checking the procedures
cc	call PREold(rar0,decr0,rar1,decr1,Dj0,DJ)
cc	print'(a,4f9.3)',' Diff. prec old-new ["] & value [deg]:',
cc     & (rarp-rar1)/pi*180*3600d0,(decrp-decr1)/pi*180*3600d0,
cc     & (rarp-rar0)/pi*180,(decrp-decr0)/pi*180
c The two precessions found to differ by less than 1"
cc		endif

	vline=vline1(1)

ccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
ccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc

191        do 15 klk=1,4   ! Main loop to reduce the four ACFs
	tsys=tsys1(klk)
	bw=bw1(klk)
	freq_LO1=lo1(1)
	ifreq=rest(klk)
	do 705 i=1,15
		if(ifreq.eq.int(restf(i))) then
 	restfreq=restf(i)
	go to 706
		end if
705	continue
c	print*,' No rest frequncy found. Assuming',rest(klk)
 	restfreq=rest(klk)

c  Now follows reduction of the autocorrelation function.
c  First calculate the average level of the last 240 channels:

706	sum=0.0
	do 200 i=3857,4096
	ACF=auto(i,klk)
200	sum = sum + ACF
 	average = sum/240.0

c Calculate the true number of samples accumulated, Nmax. This calculation
c is based on the fact that for moderately optimal autocorrelator the above
c average should contain about the number and the auto(0,klk), i.e. our
c sample counter, should be an integer multiple of the number
	multiple = nint(auto(0,klk)/average)
	Nmax = nint(auto(0,klk)/multiple)
	bias0 = average/Nmax - 1 ! extra bias due to unequal thresholds
cx	print'(a,i10,3f16.3)',' Nmin,ACFmin,mean:',Nmin,ACFmin-Nmax,bias0

c Remove the intentional hardware bias (1 added to every accumulated sample)
	do 300 j=1,4096
 300 	auto(j,klk) = auto(j,klk) - Nmax

	auto0 = auto(1,klk)	! zero-lag autocorrelation
	r0 = auto0/Nmax		! same but normalized

c	print'(a,6f8.4,2i8)',' ACF(1 - 6):', (auto(j,klk)/auto0, j=1,6)
c     &,average-Nmax,dsqrt((average-Nmax)/Nmax)*Nmax !->  537786/ 7991838

c Normalize the entire autocorrelation function

	do 400 j=1,4096
	auto(j,klk) = auto(j,klk)/auto0

c and recover the continous autocorrelation function applying about 
c proper correction for 2-level (Van Vleck) or 3-level quantization
c 400	auto(j,klk) = CorrectACF(auto(j,klk),1d0,0d0) 	! Van Vleck correct'n
c 400	auto(j,klk) = CorrectACF(auto(j,klk),r0,0d0) 	! equal thresholds
c
 400	auto(j,klk) = CorrectACF(auto(j,klk),r0,bias0) 	! unequal levels


c The frequency resolution is now 1.21*B/N, where B is the total bandwidth
c analyzed by the autocorrelator, N is the number of delay channels. Hann
c smoothing is used to reduce the sidelobe. Function is 0.5*(1+cos(pi*i/N))
c =cos(0.5*pi*i/N)**2.

	do 500 j=1,4096
	cosine = dcos(pi*(j-1)/8192.)**2
 500	auto(j,klk) = auto(j,klk)*cosine

c Now the frequency resolution is 2*B/N

c ============= Determine the placement of line in the spectrum =========

c Sky frequency of observed line vline=vline1(klk) in km/s,
c bw=BW1(klk) in MHz:
	fsky = restfreq - restfreq*(-Vdop + vline)/c
cc	fsky = rest(klk)*(1 - (-Vdop + vline)/c)

c BBC frequency of the line:
	f_IF = fsky - freq_LO1

c fvideo is the baseband or video frequency (in the spectrum) signed
c according to effective sideband (after the two frequency conversions).
c It is negative for LSB, thus when reversed spectrum obtains from FFT.

c	BBCfr(klk)=BBCfr(klk)+4	!test LSB
	fvideo = f_IF - dsign(BBCfr(klk),f_IF)

c kanalf - line-channel number in f-domain (FFT spectrum):
	NNch = 4096
	kanalf = nint(NNch*dabs(fvideo)/bw) + 1 !numbering starts with 1


c In case of LSB the output spectrum will remain as computed by FFT,
c in case of USB (i.e usually) the output spectrum will be written out
c reversed, in order that it can be regarded as a function of +velocity

		if(fvideo.lt.0d0) then
	kanalf = NNch - kanalf + 1
c q is defined so that q*NNch is (channel number - 1) in the velocity
c domain where the line lies (needed by SLAP package)
	q = -fvideo/bw
		else
	q = 1 - fvideo/bw - 1d0/NNch
		endif
	kanalv = NNch - kanalf + 1

c Velocity in the 1024 +frequency channel (straightened spectrum)
	v1024f = vline + (1024 - kanalf)*(-c*bw)/(restfreq*NNch)
c Velocity in the 1024 velocity channel (or frequency ch. 4097-1024)
	v1024v = vline + (1024 - kanalv)*(c*bw)/(restfreq*NNch)

	fc = q*NNch-1024	!-1000! number of channels to rotate the spectrum by
	fcBBC(klk)=fc
ccc	LineN = nint(q*NNch)

c Prepare data for the FFT subroutine

	fr = fc*2*pi/NN

	do 205 i=1,4096 ! 4096 = NN/2
	sin_phase=dsin((i-1)*fr)
	cos_phase=dcos((i-1)*fr)
	fft(i*2-1) = auto(i,klk)*cos_phase 	! Re(AFC)
	fft(i*2) = auto(i,klk)*sin_phase	! Im(AFC)
	fft(16387-i*2)=fft(i*2-1) 	! mirror of Re(AFC) 
205	fft(16388-i*2)=-fft(i*2)	! mirror of Im(AFC)
	fft(NN+1) = 0! set this Re 'hole' to 0
	fft(NN+2) = 0! set this Im 'hole' to 0

c the above loop includes now fine spectrum rotation to move the line 
c to 1024 channel [by multiplication by exp[sqrt(-1)*phase], so that:

	q=.25d0	

	call FOUR1(fft,NN,1) ! standard Fast Fourier Transform routine

c This recovers the original data
c	call FOUR1(fft,NN,1)
c	print'(8f9.5)',fft(1)/NN,fft(3)/NN,fft(5)/NN,
c     & (fft(8191+i*2)/NN,i=0,4)

c============================================================

      rMean(klk)  =  bias0*100
      ACF0(klk)   =  r0
      V_sigma(klk)=  ClipLevel(r0)

	write(16,2109)
	write(16,2110)int(rahh),int(ramm),int(rass),int(decdd),
     & int(decmm),int(decss)
	write(16,2111)int(glonddd),int(glonmm),int(glatdd),int(glatmm)
	write(16,2111)int(azddd),int(azmm),int(eldd),int(elmm)
	write(16,2112) int(date5),im,mod(int(date7),100)
	write(16,2113)int(lsthh),int(lstmm),int(lstss)
	write(16,3114)tsys
	write(16,2114) 0
	write(16,2114) klk-1
	write(16,2118)
	write(16,2115) NN/2,bw,q,vline,restfreq

	write(16,110)  sname 
	write(16,2119)
	write(16,2116) iUThh,iUTmm,iUTss,int(dscan_s)

c Scale the spectrum in mK (multiply by Tsys*1000)
	ts=tsys*1000
	if(ts.le.0.) ts=1000*1000d0

c Write the spectrum as a function of increasing velocity
	  if(zn.eq.'&') then ! 

c Write out the modulus and complex spectrum. The spectrum should
c have only the real part, but for tests see both complex components
	write(16,'(a,i1/a)') '    Full spectrum of ACF in BBC',klk
     &,'    Power         Re         Im'
	write(16,'(3F11.3)') (dsqrt(fft(i)**2+fft(i+1)**2)*ts,
     &fft(i)*ts,fft(i+1)*ts,i=1,NN*2,2)
	
	  else

c Now output in the export format (for use with other packages)
	kstart=1  ! first canal (to write out lower half of spectrum)
		if(fvideo.gt.0) then	! here for the upper half
	kstart=NN+3	! = 8195
	fft(2*NN+1)=fft(1)	! =fft(16385)
		end if
c Only real part of complex spectrum is written out:
	write(16,2117) (fft(i)*ts,i=kstart,kstart+8190,2)

	  end if


c	write(*,'(a,f7.3,a,f5.4)') '            bias0 (bias of zero):'
c     & , bias0*100d0,'%      N0/Nmax (optimal is .5485):',r0
c      write(*,*)

 15     continue  		! end of loop of the four ACFs
ccccccccccccc2cccccccccccccccccccccc
ccccccccccccc2cccccccccccccccccccccc



c====== Print and write out frequencies and statistics =======
	if(zn.eq.'#') go to 1333
	print*,'   f(LSR)/MHz   f(sky)    LO1(RF)   LO2(BBC)  fvideo'//
     & '   V(Dopp) [km/s] V(LSR)'

	print'(2x,3f11.4,f10.4,f8.4,f10.4,f14.4)', restfreq,fsky,freq_LO1,
     &BBCfr(klk),fvideo,-Vdop,vline

	print'(a,i5,a,f9.3,a)','  ===> Frequency domain: line is in '
     & //'channel No',kanalf,',   V1024f =', v1024f,' km/s'
	print'(a,f6.5,a,i11,a,f9.3,a)','  ===> Velocity domain (',
     &(c*bw)/(restfreq*NNch),' km/s/ch):'
     & ,kanalv,',   V1024v =', v1024v,' km/s'

	if(fc.ge.0) print'(a,f8.3,a)','  Output spectra were '
     &//'rotated left by', fcBBC(1),' channels.'
	if(fc.lt.0) print'(a,f8.3,a)','  Output spectra were '
     &//'rotated right by', -fcBBC(1),' channels.'
c	if(fc.eq.0) print'(a,f6.2,a)','  Output spectra not shifted'

        if(fvideo.gt.0) date6= ' (USBeff)'
        if(fvideo.lt.0) date6= ' (LSBeff)'
        write(*,'(3x,a,i11,T29,4(8x,3hBBC,i1))') 'ACFs'//date6(1:9)
     & //', Nmax:',Nmax,(i,i=1,4)
        write(*,'(1x,a,T30,4f12.4)') ' r0=N0/Nmax (best is .5485)', ACF0
        write(*,'(1x,a,T30,4f12.4)') ' rMean (bias of zero, %)',rMean
        write(*,'(1x,a,T30,4f12.4)') ' Threshold (u=V/Vrms)', v_sigma
 1333   continue
 9999   continue
        close(1)


	if(zn.ne.'*') stop



 110	  format(A)
 2109   format(3H???)
 2110   format(6I6)
 2111   format(4I6)
 2112   format(I6.2,2I2.2,I2.2)
 2113   format(3I6)
 2114   format(I6)
 3114   format(f8.3)
 2115   format(I12,F15.7,F15.7,F11.4,F18.5)
 2116   format(4I8)
 2117   format(8F10.1)
 2118   format(3H$$$)
 2119   format(3H***)

c	do 1 i0=0,2 ! test of correction function
c	do 1 i=0,10
c	r=i/10d0
c	ap=CorrectACF(r,i0*.5d0+.1,0d0)
c	am=CorrectACF((-1)**i0*r,i0*.5d0+.1,.0003d0)
c1	print*,r,ap,am
c	if(i.gt.0) stop

c1	print*,' N/Nmax of: '
c	read(*,*) x
c	clipL=ClipLevel(dabs(x))
c	print*,clipL
c	if(x.gt.-1) go to 1 

c Rewrite to another file same spectrum in four columns 
	rewind(16)
	do 145 i=1,4096
	do 145 j=1,4
145	auto(i,j)=0
	open(17,file=outfile(1:lenOut-3)//"txt")
	Ns=0
146	do 148,i=1,16384,8
		if(mod(i-1,4096).eq.0) then
147	read(16,'(a///)',end=150) rec
	read(16,*) idate
	read(16,'(////a)') rec
c	print*,rec
	read(16,*) NNch,bw,q,vline,restfreq
	read(16,'(a/)') name
	read(16,*)  iUThh,iUTmm,iUTss,inttime
		endif
148	read(16,*) (fft(i+j),j=0,7)

	Ns=Ns+1
	write(17,'(i4,a,f11.5,a)') Ns,', source: '//name(1:10)
     & //' f:',restfreq,' MHz'
	write(17,'(a,i5,2(1h.,i2.2),1h,,i3,2(1h:,i2.2),a,i3,a)') 
     & ' Date, UT:',2000+mod(idate,100),mod(idate/100,100),
     & idate/10000,iUThh,iUTmm,iUTss,', dur.:',inttime,'s'
	write(17,'(a,f6.3,f10.7,f9.3/4(5x,3hBBC,i1,1x))') 
     & ' BW, q, vline:',bw,q,vline,1,2,3,4
	write(17,'(4F10.1)') ((fft(i+j*4096),j=0,3),i=1,4096)



	do 149 j=1,4
	do 149 i=1,4096
149	auto(i,j)=auto(i,j)+fft(i+(j-1)*4096)
	go to 146

150	if(Ns.eq.1) go to 9998
	write(17,'(/a,i4,a)') ' Mean of',Ns,' spectra of "'
     & //outfile(1:lenOut)//'" file' 
	write(17,'(4F10.1)')  ((auto(i,j)/Ns,j=1,4),i=1,4096)

9998	end

c---------------------------------------------------------------

	real*8 function CorrectACF(ri,r0,rMean)
c Computes correction to autocorrelation function for a few cases
c of a 3- and 2-level autocorrelator

c ri - correlation coefficient for any lag channel (normalized to r0)
c r0 - raw correlation coefficient for lag zero (0 delay), 
c rMean - average raw coefficient for ACF tail (larger lags)
	implicit real*8 (a-h,o-z)
	data ifirst,r00/0,0d0/

	if(rMean.gt.1d-5) go to 100 

c To be safe first limit the measured ACF to the 0 to 1 range
c since it should be so normalized (1 in the lag zero bin)
	r=min(1d0,dabs(ri))
		if(r0.gt..0d0.and.r0.le.0.3d0) then
c V/Vrms = 1.9 
	r=r*0.0574331d0 ! the number is the lag zero correlation in this case
	rho= r*(60.50861d0 + r*(-1711.23607d0
     &  + r*(26305.13517d0 - r*167213.89458d0)))/0.994626951043838d0
	go to 1
		else if(r0.gt..3d0.and.r0.le.0.9d0) then
c Correction function for 3-level autocorrelator with clipping level to 
c input power ratio of 0.6 (for optimally set autocorrelator).

c rescale to have it normalized to 0.548506
	r=r*0.548506d0
	rho = (r*(2.214d0 + r*(0.85701d0 + r*(-7.67838d0 	!3.14776d-4 + 
     & + r*(22.42186d0 - r*24.896d0)))))/0.998609598617374d0
	go to 1
		else if(r0.gt..9d0) then 	! van Vleck correction
	rho=dsin(1.570796326794897d0*r)
	go to 1
		endif
	if(ifirst.gt.0.and.dabs(r00-r0).lt.1d-5) return
	print*,'    Unknown correction for this leg-zero value: ',r0
	ifirst=1
	r00=r0
	return
c Assign original sign to the corrected correlation coefficient
1	CorrectACF = dsign(rho,ri)
	return

c Here use is made of a numerical solution for 3-Level correlator whose
c thresholds are u1 = .6 (i.e. .6 rms voltage) and 1.09*u1 (TCFA case),
c which results in r0 = 0.5308086700535347 and rMean = 0.000590027*r0 =
c = 0,00031319. 
c the inner part (|ri|<.40, |r|<.51) fits this poly
c       -0.0007292201019684441d0 + 1.2358980680949918d0*ri
c     & - 0.11565632506887912d0*ri**3 + 0.01573239969731158d0*ri**5

100	ri2 = ri**2
		if(dabs(ri).le..5d0) then
c For thresholds u1=.8 and u2=1.09*u1 we find r0=0.4034495523524542, 
c rMean=0.4034495523524542*0.00101651=0,0004101
c the inner part (|ri|<.40, |r|<.51) fits this poly
c     -0.0012963719561472377 + 1.2752159590669587*ri -
c      0.028176815411414965*ri**3 - 0.04999632728104895*ri**5
c Difference is:  
c    -0.0005671518541787936 + 0.03931789097196692*ri + 
c    0.08747950965746415*ri**3 - 0.06572872697836053*ri**5
c Now follows linear interpolation between the two poly's
c	fac = -(r0 - 0.53080867d0) / (0.53080867d0 - 0.4034495523524542d0) =
	fac = + 4.167810515925d0  - r0*7.8518131881775d0
	a = -0.0007292201019684441d0 - 0.0005671518541787936d0*fac
	b =  1.2358980680949918d0 + 0.03931789097196692d0*fac
	c = -0.11565632506887912d0 + 0.08747950965746415d0*fac
	d =  0.01573239969731158d0 - 0.06572872697836053d0*fac
	CorrectACF = a + (b + (c + d*ri2)*ri2)*ri
		elseif(ri.gt.0) then ! this is for upper part only
	CorrectACF = -1.1568973833585783d0 + 10.27012449073475d0*ri
     & - 27.537554958512125d0*ri2 + 40.54762923890069d0*ri**3
     & - 28.758995213769058d0*ri2**2 + 7.635693826008257d0*ri**5
c approx = (1-ri)*(0.62777-0.60000)/(1-0.49721) * (0.53080867 - r0)
c  /(0.53080867d0 - 0.4034495523524542d0)
c     & + 0.43367d0 * (1 - ri) * (0.53080867 - r0)
c cosine approx
     & + 0.21804485d0 * (0.53080867 - r0) * dcos(3.12416*(ri-0.49721))
		else ! this is for lower part (ri<-.5)
c Valid for entire span -1 < ri <= 1
c	CorrectACF = -0.0007523869941886707d0 + ri*(1.2434366419450569d0 + 
c     & ri2*(-0.25708355069094385d0 + ri2*(0.687074234438215d0 +
c     & ri2*(-1.060109480493657d0 + ri2*0.3874213372133397d0))))
c For |ri| > .5 this fit is somewhat better:

	CorrectACF = -0.0007466171982634772d0 + ri*(1.2660000881004778d0 + 
     & ri2*(-0.4237089538779861d0 + ri2*(1.0910718879007775d0 +
     & ri2*(-1.452946181286572d0 + ri2*0.5203345789827301d0))))
c approx = (-1-ri)*(0.62880-0.60000)/(1-0.49595) * (0.53080867 - r0)
c  /(0.53080867 - 0.4034495523524542)
c     & + 0.4486305d0 * (-1 - ri) * (0.53080867 - r0)
cosine approx
     & + 0.22613222d0 * (0.53080867 - r0) * dcos(3.11635*(ri-0.49595))
		endif
	end
c===========================
	real*8 function ClipLevel(ratio)
c ratio = N/Nmax of the zero-lag autocorrelator channel
c The formula is ratio = 1 - Erf(ClipLevel/dsqrt(2))
	implicit real*8 (a-h,o-z)
	Err = 1 - ratio
	x=0
	do 1 i=1,100
	dE=Erf(x+.01)-Erf(x)
	x=x+(Err-Erf(x))*.01/dE
	if(dabs(Err-Erf(x)).lt.0.0001) go to 2
1	continue
2	ClipLevel = dsqrt(2d0)*x
c	print*,i
	end

	real*8 function Erf(x)
c Error .le. 1.5e-7  (approximation taken from Mathematical Book of ...)
	implicit real*8 (a-h,o-z)
	t=1/(1+0.3275911d0*x)
	erf= 1 -t*(0.254829592d0 + t*(-0.284496736d0 + t*(1.421413741d0 +
     & t*(-1.453152027d0 + t*1.061405429d0))))*dexp(-x**2)
	end


      SUBROUTINE FOUR1(DATA,NN,ISIGN)
c Replaces data[1:2*nn] by its discrete Fourier transform, if
c isign is input as 1; or replaces data[1:2*nn] by nn times its
c inverse discrete Fourier transform, if isign is input as -1.
c data is a complex array of length nn or, equivalently, a real
c array of length 2*nn. nn MUST be an integer power of 2
c (this is not checked for!).
	implicit real*8 (a-h,o-z)
c      REAL*8 WR,WI,WPR,WPI,WTEMP,THETA
      DIMENSION DATA(*)
      N=2*NN
      J=1
      DO 11 I=1,N,2
        IF(J.GT.I)THEN
          TEMPR=DATA(J)
          TEMPI=DATA(J+1)
          DATA(J)=DATA(I)
          DATA(J+1)=DATA(I+1)
          DATA(I)=TEMPR
          DATA(I+1)=TEMPI
        ENDIF
        M=N/2
1       IF ((M.GE.2).AND.(J.GT.M)) THEN
          J=J-M
          M=M/2
        GO TO 1
        ENDIF
        J=J+M
11    CONTINUE
      MMAX=2
2     IF (N.GT.MMAX) THEN
        ISTEP=2*MMAX
        THETA=6.28318530717959D0/(ISIGN*MMAX)
        WPR=-2.D0*DSIN(0.5D0*THETA)**2
        WPI=DSIN(THETA)
        WR=1.D0
        WI=0.D0
        DO 13 M=1,MMAX,2
          DO 12 I=M,N,ISTEP
            J=I+MMAX
            TEMPR=WR*DATA(J)-WI*DATA(J+1)
            TEMPI=WR*DATA(J+1)+WI*DATA(J)		!
            DATA(J)=DATA(I)-TEMPR
            DATA(J+1)=DATA(I+1)-TEMPI		!
            DATA(I)=DATA(I)+TEMPR
            DATA(I+1)=DATA(I+1)+TEMPI		!
12        CONTINUE
          WTEMP=WR
          WR=WR*WPR-WI*WPI+WR
          WI=WI*WPR+WTEMP*WPI+WI
13      CONTINUE
        MMAX=ISTEP
      GO TO 2
      ENDIF
      RETURN
      END
C***********************************************************

	subroutine Eq2HorRT32(D,t,Alt,Az)

c Converts equatorial (D,t - declination, hour angle) into
c horizontal (Alt,Az - altitude, azimuth) coordinates at
c geographical latitude fi [all angles expressed in radians]

c Przelicza wspolrzedne rownikowe (deklinacja D i kat godzinny t)
c na horyzontalne (wysokosc Alt i azymut Az) na szerokosci
c geograficznej fi [wszystkie katy sa wyrazone w radianach]

	implicit real*8 (a-h,o-z)
	data TwoPi/6.2831853071795864769d0/
	sinfi = 0.79963707991d0 	!dSIN(fi)=sin(53.09546 deg)
	cosfi = dSQRT(1 - sinfi*sinfi)
	Az = dATAN2(dSIN(t),sinfi*dCOS(t) - dTAN(D)*cosfi)
	Alt= dASIN(dSIN(D)*sinfi + dCOS(D)*cosfi*dCOS(t))
	Az = dMOD(Az + TwoPi,TwoPi)
	end


	subroutine VdRT32(dj, ra, dec, aLMST, Vsun, Vobs, Vtot)
c  Jednostki:            d rad   rad  rad    km/s  km/s km/s

c Oblicza rzut predkosci, Vtot [km/s], teleskopu RT32 (Piwnice
c k. Torunia) na kierunek obserwowanego zrodla o wspolrzednych
c     ra, dec - rektascensja i deklinacja [rad] przeprecesowane 
c na zadany moment czasu:
c     dj - data julianska (UTC)
c     aLMST - sredni czas gwiazdowy dla polozenia RT32 [rad]
c     Vsun - predkosc Slonca (ku apeksowi) jest uwzgledniona w Vtot
c dlatego, jesli nie chcemy jej uwzgledniac, trzeba uzyc Vtot-Vsun.
c Maksymalna roznica Vtot w stosunku do obliczen scislych z
c wykorzystaniem numerycznych efemeryd JPL w latach 1990 - 2019
c jest mniejsza niz 0.57 m/s

	implicit real*8 (a-h,o-z)
	real*8 VHelio(3),ve(3)
	real*4 dtuts,y
	data pi/3.141592653589793d0/

	ras=18*pi/12d0 ! Wspolrzedne apeksu Slonca  rekt. (epoch J1900)
	d=30*pi/180d0  ! 			    dekl.
	vSun0=20       ! km/s
	call PREold(ras,d,rav,dv,2415020.d0,dj) ! precesja tych wpolrz.
	cdec=dcos(dec)
	sdec=dsin(dec)
	vSun=vSun0*(dsin(dv)*sdec+dcos(dv)*cdec*dcos(ra-rav))

c x=3638.55851  y=1221.96972  z=5077.03676 <- wspolrz. RT32 [km]
c (wg.: P.Charlot et al., 2001, Proc. 15th Working Meet. Europ. VLBI
c for Geodesy and Astrometry, 194-200)
c ro=sqrt(x^2+y^2), along=atan(y,x)=0.32400392423rad=pi*0.103133652246
	ro=3838.2701869d0	! skladowa rownikowa w km
	albypi=0.103133652246d0	! along/pi
	vhor=2*pi*ro/(24*3600)*1.002737909350795d0	!km/s
c vhor ma kierunek wschodni, tj. decl=0, ra=almst+pi/2
c sredni czas gwiazdowy miejsca
	t=dj-2451545.D0
	aLMST=pi*dmod(5.55811454652d0+dmod(t+t,2d0)+
     * t*(.547581870159d-2+t*(1.61549d-15-t*1.473d-24))+albypi,2d0)
	ravhor=aLMST+pi/2
	vobs=vhor*cdec*dcos(ra-ravhor)

	y=2000+t/365.25		! przyblizony rok
	dje=dj+dtuts(y)/86400		! czas efemeryd
	call BARVEL(DJE,0.d0,VHelio,ve)	
c ve zawiera predkosc wzgledem barycentrum Ukladu Slonecznego
	vEarth=(ve(1)*dcos(ra)+ve(2)*dsin(ra))*cdec+ve(3)*sdec

	Vtot = vSun + vEarth + vobs
	end

	function dtuts(y)
	dimension idt(32),dt(235)		! dt(235=2014-1780+1)
c wg: FR Stephenson, LV Morrison, 1984, Phil Trans R Soc Lond A313, 47
c iy 1630 - 1775 (1625 dodalem wg rownania; 1780 z nast.)
	Data idt/78,    85,72,62,54,48,43,37,32,26,21,16,12,10,9,9,9,
     * 10,10,11,11,11,12,12,13,13,14,15,16,16,17,    17/
c iy 1780 - 1859
	Data dt/2*16.9,17.,6*17.1,17.,16.9,16.7,16.5,16.2,15.9,15.6,15.2
     *,14.8,14.4,14.1,13.7,13.4,13.1,12.9,12.7,12.6,11*12.5,12.4,12.3,
     *12.2,12.,11.7,11.4,11.1,10.6,10.2,9.6,9.1,8.6,8.,7.5,7.,6.6,6.3,6.
     *,5.8,5.7,3*5.6,5.7,5.8,5.9,6.1,6.2,6.3,6.5,6.6,6.8,6.9,7.1,7.2,
     *7.3,7.4,7.5,7.6,2*7.7,2*7.8,
c iy 1860 - 1980
     *7.88,7.82,7.54,6.97,6.4,6.02,5.41,4.1,2.92,1.82,1.61,
     *.1,-1.02,-1.28,-2.69,-3.24,-3.64,-4.54,-4.71,-5.11,-5.4,-5.42,
     *-5.2,2*-5.46,-5.79,-5.63,-5.64,-5.8,-5.66,-5.87,-6.01,-6.19,
     *-6.64,-6.44,-6.47,-6.09,-5.76,-4.66,-3.74,-2.72,-1.54,-.02,1.24,
     *2.64,3.86,5.37,6.14,7.75,9.13,10.46,11.53,13.36,14.65,16.01,17.2,
     *18.24,19.06,20.25,20.95,21.16,22.25,22.41,23.03,23.49,23.62,
     *23.86,24.49,24.34,24.08,24.02,24.,23.87,23.95,23.86,23.93,23.73,
     *23.92,23.96,24.02,24.33,24.83,25.3,25.7,26.24,26.77,27.28,27.78,
     *28.25,28.71,29.15,29.57,29.97,30.36,30.72,31.07,31.35,31.68,
     *32.18,32.68,33.15,33.59,34.,34.47,35.03,35.73,36.54,37.43,38.29,
     *39.2,40.18,41.17,42.22,43.37,44.48,45.47,46.46,47.52,48.53,49.59,
     *50.54,
c iy 1981 - 2014 (uaktualniono 2010.08.19 wg. Astron.Almanac 2011)
c iy:  1981    82    83     84    85   86    87    88    89    90   91
     *51.38,52.17,52.96,53.79,54.34,54.87,55.32,55.82,56.30,56.86,57.57
cc     1992   93    94    95    96     97    98    99   2000   1
     *,58.31,59.12,59.98,60.78,61.63,62.29,62.97,63.47,63.83,64.09,
c                 (AA data extrapolated to 2010 - 2014)
cc    2002   3     4     5     6    7     8     9    10   
     *64.3,64.47,65.57,64.69,64.85,65.15,65.46,65.78,66.1,
cc    2011 12  13 14
     *66.4,67.,67,67./

c Uaktualnienie tabeli dt: dopisanie N nowych wartosci powiazac ze
c zwiekszeniem wymiaru tabeli dt o N oraz w nastepnym wierszu
c powiekszyc graniczny rok po "if(iy.gt." takze o N.

	iytab=2014	!!! -> wymiar tab. dt(ii): ii=iytab+1-1780

	iy=y
	f=y-iy
	if(iy.gt.iytab-1.or.iy.lt.1637) go to 2

	if(iy.lt.1780) go to 1
	dtuts=dt(iy-1779)*(1-f)+dt(iy-1778)*f
	return

1	i=(iy-1620)/5
cc	dtuts=idt(i)+(iy-i*5-1619.5)*(idt(i+1)-idt(i))/5.
	dtuts=idt(i)+(y-i*5-1620)*(idt(i+1)-idt(i))/5.
	return
2	t=(y-1800)/100.
c w zasadzie wstecz tylko do ok. 700 BC
	if(iy.lt.948) dtuts=(44.3*t+320)*t+1360.
	if(iy.ge.948) dtuts=25.5*t*t 	! 44 s dla ciaglosci; nizej

c musze odjac wartosc skoku dla ciaglosci z danymi obserw. w XXI w.
		if(iy.ge.iytab) then
	dtutii=dt(iytab+1-1780)		! ostatnia wartosc w tabeli
	dtutform=25.5*((iytab-1800)/100.)**2 ! odpwiada jej ta wg wzoru
	dtuts= dtuts-(dtutform-dtutii)
		endif
	end

	SUBROUTINE BARVEL(DJE,DEQ,DVELH,DVELB)

C Wg: P. Stumpff, 1980, Astron. Astrophys. Suppl. Ser. 41, 1-8.

C CALCULATES HELIOCENTRIC AND BARYCENTRIC VELOCITY COMPONENTS OF THE EARTH.
C THE LARGEST DEVIATIONS FROM THE JPL-DE96 ARE 42 CM/S.
c W latach 1999 -2020 stwierdzono odchylki od JPL DE405 <60 cm/s (KB)

C GIVEN  DJE = JULIAN EPHEMERIS DATE
C  	DEQ = EPOCH OF MEAN EQUATOR AND EQUINOX. IF DEQ=0, BOTH VECTORS
C	    DVELH AND DVELB ARE REFERRED TO MEAN EQUATOR AND EQUINOX 
C	    OF DATE (DJE).

C RESULT DVELH(K) = HELIOCENTRIC, DVELB(K) = BARYCENTRIC VELOCITY COMPONENTS.
C 	    (K=1,2,3 --- DX/DT,DY/DT,DZ/DT; UNIT=KM/S [Bar] i A.U./S [Hel])

	IMPLICIT REAL*8 (D)
	DIMENSION DVELH(3),DVELB(3),SN(4)
	DIMENSION DCFEL(3,8),DCEPS(3),CCSEL(3,17),DCARGS(2,15),
     *	CCAMPS(5,15),CCSEC(3,4),DCARGM(2,3),CCAMPM(4,3),CCPAMV(4)
  	EQUIVALENCE (SORBEL(1),E),(FORBEL(1),G)

	COMMON/BARXYZ/DPREMA(3,3),DPSI,D1PDRO,DSINLS,DCOSLS,DSINEP,DCOSEP,
     * FORBEL(7),SORBEL(17),SINLP(4),COSLP(4),SINLM,COSLM,SIGMA,IDEQ

	DATA DC2PI/6.2831853071796D0/,CC2PI/6.283185/,
     * DC1/1.0D0/,DCT0/2415020.D0/,DCJUL/36525D0/,DCBES/.313D0/,
     * DCTROP/365.24219572D0/,DC1900/1900.D0/

C CONSTANTS DCFEL(I,K) OF FAST CHANGING ELEMENTS

	DATA DCFEL/1.7400353D+00, 6.2833195099091D+02, 5.2796D-6,
     *		 6.2565836D0,   6.2830194572674D2,  -2.6180D-6,
     *		 4.7199666D0,   8.3997091449254D3,  -1.9780D-5,
     *		 1.9636505D-1,  8.4334662911720D3,  -5.6044D-5,
     *		4.1547339D0,    5.2993466764997D1,   5.8845D-6,
     *		4.6524223D0,    2.1354275911213D1,   5.6797D-6,
     *		4.2620486D0,    7.5025342197656D0,   5.5317D-6,
     *		1.4740694D0,    3.8377331909193D0,   5.6093D-6/

	DATA DCEPS/4.093198D-1,-2.271110D-4,-2.860401D-8/
	DATA CCSEL/1.675104E-2,-4.179579E-5,-1.260516E-7,
     *		2.220221E-1, 2.809917E-2, 1.852532E-5,
     *		1.589963E0,  3.418075E-2, 1.4302E-5,
     *		2.994089E0,  2.590824E-2, 4.155840E-6,
     *		8.155457E-1, 2.486352E-2, 6.836840E-6,
     *		1.735614E0,  1.763719E-2, 6.370440E-6,
     *		1.968564E0,  1.524020E-2,-2.517152E-6,
     *		1.282417E0,  8.703393E-3, 2.289292E-5,
     *		2.280820E0,  1.918010E-2, 4.484520E-6,
     *		4.833473E-2, 1.641773E-4,-4.654200E-7,
     *		5.589232E-2,-3.455092E-4,-7.388560E-7,
     *		4.634443E-2,-2.658234E-5, 7.757E-8,
     *		8.997041E-3, 6.329728E-6,-1.939256E-9,
     *		2.284178E-2,-9.941590E-5, 6.787400E-8,
     *		4.350267E-2,-6.839749E-5,-2.714956E-7,
     *		1.348204E-2, 1.091504E-5, 6.903760E-7,
     *		3.106570E-2,-1.665665E-4,-1.590188E-7/

	DATA DCARGS/5.0974222D0,-7.8604195454652D2,
     *3.9584962D0,-5.7533848094674D2,
     *1.6338070D0,-1.1506769618935D3,
     *2.5487111D0,-3.9302097727326D2,
     *4.9255514D0,-5.8849265665348D2,
     *1.3363463D0,-5.5076098609303D2,
     *1.6072053D0,-5.2237501616674D2,
     *1.3629480D0,-1.1790629318198D3,
     *5.5657014D0,-1.0977134971135D3,
     *5.0708205D0,-1.5774000881978D2,
     *3.9318944D0, 5.296346478D1,
     *4.8989497D0, 3.9809289073258D1,
     *1.3097446D0, 7.7540959633708D1,
     *3.5147141D0, 7.9618578146517D1,
     *3.5413158D0,-5.4868336758022D2/

	DATA CCAMPS/
     *-2.279594E-5, 1.407414E-5, 8.273188E-6, 1.340565E-5,-2.490817E-7,
     *-3.494537E-5, 2.860401E-7, 1.289448E-7, 1.627237E-5,-1.823138E-7,
     * 6.593466E-7, 1.322572E-5, 9.258695E-6,-4.674248E-7,-3.646275E-7,
     * 1.140767E-5,-2.049792E-5,-4.747930E-6,-2.638763E-6,-1.245408E-7,
     * 9.516893E-6,-2.748894E-6,-1.319381E-6,-4.549908E-6,-1.864821E-7,
     * 7.310990E-6,-1.924710E-6,-8.772849E-7,-3.334143E-6,-1.745256E-7,
     *-2.603449E-6, 7.359472E-6, 3.168357E-6, 1.119056E-6,-1.655307E-7,
     *-3.228859E-6, 1.308997E-7, 1.013137E-7, 2.403899E-6,-3.736225E-7,
     * 3.442177E-7, 2.671323E-6, 1.832858E-6,-2.394688E-7,-3.478444E-7,
     * 8.702406E-6,-8.421214E-6,-1.372341E-6,-1.455234E-6,-4.998479E-8,
     *-1.488378E-6,-1.251789E-5, 5.226868E-7,-2.049301E-7,0.E0,
     *-8.043059E-6,-2.991300E-6, 1.473654E-7,-3.154542E-7,0.E0,
     * 3.699128E-6,-3.316126E-6, 2.901257E-7, 3.407826E-7,0.e0,
     * 2.550120E-6,-1.241123E-6, 9.901116E-8, 2.210482E-7,0.e0,
     *-6.351059E-7, 2.341650E-6, 1.061492E-6, 2.878231E-7,0.e0/

	DATA CCSEC3/-7.757020E-8/
	DATA CCSEC/ 1.289600E-6,5.550147E-1,2.076942E0,
     *3.102810E-5,4.035027E0, 3.525565E-1,
     *9.124190E-6,9.990265E-1,2.622706E0,
     *9.793240E-7,5.508259E0, 1.559103E1/
     
	DATA DCSLD/1.990987D-7/, CCSGD/1.990969E-7/
	DATA CCKM/3.122140E-5/,CCMLD/2.661699E-6/,CCFDI/2.399485E-7/
	DATA DCARGM/5.1679830D0,8.3286911095275D3,
     *5.4913150D0,-7.2140632838100D3,
     *5.9598530D0, 1.5542754389685D4/
	DATA CCAMPM/
     * 1.097594E-1,2.896773E-7,5.450474E-2, 1.438491E-7,
     *-2.223581E-2,5.083103E-8,1.002548E-2,-2.291823E-8,
     * 1.148966E-2,5.658888E-8,8.249439E-3, 4.063015E-8/
	DATA CCPAMV/8.326827E-11,1.843484E-11,1.988712E-12,1.881276E-12/,
     *     DC1MME/.99999696D0/
     *     ,DAUKM/1.4959787D8/ !dolozyl KB (2003.03.28)

C  EXECUTION

	IDEQ=DEQ
	DT=(DJE-DCT0)/DCJUL
	T=DT
	DTSQ=DT*DT
	TSQ=DTSQ
	DO 100 K=1,8
	DLOCAL=DMOD(DCFEL(1,K)+DT*DCFEL(2,K)+DTSQ*DCFEL(3,K),DC2PI)
	IF(K.EQ.1) DML=DLOCAL
100   IF(K.NE.1) FORBEL(K-1)=DLOCAL
	DEPS=DMOD(DCEPS(1)+DT*DCEPS(2)+DTSQ*DCEPS(3),DC2PI)
	DO 200 K=1,17
200	SORBEL(K)=AMOD(CCSEL(1,K)+T*CCSEL(2,K)+TSQ*CCSEL(3,K),CC2PI)
	DO 300 K=1,4
300	SN(K)=SIN(AMOD(CCSEC(2,K)+T*CCSEC(3,K),CC2PI))
	PERTL=   CCSEC(1,1)*SN(1)+CCSEC(1,2)*SN(2)+
     +(CCSEC(1,3)+T*CCSEC3)*SN(3)+CCSEC(1,4)*SN(4)
	PERTLD=0.
	PERTR =0.
	PERTRD=0.
	DO 400 K=1,15
	A=DMOD(DCARGS(1,K)+DT*DCARGS(2,K),DC2PI)
	COSA=COS(A)
	SINA=SIN(A)
	PERTL=PERTL+CCAMPS(1,K)*COSA+CCAMPS(2,K)*SINA
	PERTR=PERTR+CCAMPS(3,K)*COSA+CCAMPS(4,K)*SINA
	IF(K.GE.11) GO TO 400
	PERTLD=PERTLD+(CCAMPS(2,K)*COSA-CCAMPS(1,K)*SINA)*CCAMPS(5,K)
	PERTRD=PERTRD+(CCAMPS(4,K)*COSA-CCAMPS(3,K)*SINA)*CCAMPS(5,K)
400	CONTINUE
	ESQ=E*E
	DPARAM=DC1-ESQ
	PARAM=DPARAM
	TWOE=E+E
	TWOG=G+G
	PHI=TWOE*((1.-ESQ*.125)*SIN(G)+E*.625*SIN(TWOG)+
     +     ESQ*.5416667*SIN(G+TWOG))
	F=G+PHI
	SINF=SIN(F)
	COSF=COS(F)
	DPSI=DPARAM/(DC1+E*COSF)
	PHID=E*CCSGD*((2.+ESQ*3.)*COSF+E*(2.5-SINF*SINF))
	PSID=E*CCSGD*SINF/SQRT(PARAM)

	D1PDRO=DC1+PERTR
	DRD=D1PDRO*(PSID+DPSI*PERTRD)
	DRLD=D1PDRO*DPSI*(DCSLD+PHID+PERTLD)
	DTL=DMOD(DML+PHI+PERTL,DC2PI)
	DSINLS=DSIN(DTL)
	DCOSLS=DCOS(DTL)
	DXHD=DRD*DCOSLS-DRLD*DSINLS
	DYHD=DRD*DSINLS+DRLD*DCOSLS

	PERTL=0.
	PERTLD=0.
	PERTP=0.
	PERTPD=0.
	DO 500 K=1,3
	A=DMOD(DCARGM(1,K)+DT*DCARGM(2,K),DC2PI)
	SINA=SIN(A)
	COSA=COS(A)
	PERTL=PERTL+CCAMPM(1,K)*SINA
	PERTLD=PERTLD+CCAMPM(2,K)*COSA
	PERTP=PERTP+CCAMPM(3,K)*COSA
500	PERTPD=PERTPD-CCAMPM(4,K)*SINA

	TL=FORBEL(2)+PERTL
	SINLM=SIN(TL)
	COSLM=COS(TL)
	SIGMA=CCKM/(1.+PERTP)
	A=SIGMA*(CCMLD+PERTLD)
	B=SIGMA*PERTPD
	DXHD=DXHD+A*SINLM+B*COSLM
	DYHD=DYHD-A*COSLM+B*SINLM
	DZHD=-SIGMA*CCFDI*COS(FORBEL(3))

	DXBD=DXHD*DC1MME
	DYBD=DYHD*DC1MME
	DZBD=DZHD*DC1MME
	DO 600 K=1,4
	PLON=FORBEL(K+3)
	POMG=SORBEL(K+1)
	PECC=SORBEL(K+9)
	TL=AMOD(PLON+2.*PECC*SIN(PLON-POMG),CC2PI)
	SINLP(K)=SIN(TL)
	COSLP(K)=COS(TL)
	DXBD=DXBD+CCPAMV(K)*(SINLP(K)+PECC*SIN(POMG))
	DYBD=DYBD-CCPAMV(K)*(COSLP(K)+PECC*COS(POMG))
600	DZBD=DZBD-CCPAMV(K)*SORBEL(K+13)*COS(PLON-SORBEL(K+5))

	DCOSEP=DCOS(DEPS)
	DSINEP=DSIN(DEPS)
	DYAHD=DCOSEP*DYHD-DSINEP*DZHD
	DZAHD=DSINEP*DYHD+DCOSEP*DZHD
	DYABD=DCOSEP*DYBD-DSINEP*DZBD
	DZABD=DSINEP*DYBD+DCOSEP*DZBD
C Ponizej czynnik DAUKM dolozony przez KB
	IF(IDEQ.NE.0) GO TO 700
	DVELH(1)=DXHD
	DVELH(2)=DYAHD
	DVELH(3)=DZAHD
	DVELB(1)=DXBD*DAUKM
	DVELB(2)=DYABD*DAUKM
	DVELB(3)=DZABD*DAUKM
	RETURN

700	DEQDAT=(DJE-DCT0-DCBES)/DCTROP+DC1900
	CALL PREc(DEQDAT,DEQ,DPREMA)
	DO 710 N=1,3
	DVELH(N)=DXHD*DPREMA(N,1)+DYAHD*DPREMA(N,2)+DZAHD*DPREMA(N,3)
710	DVELB(N)=
     *(DXBD*DPREMA(N,1)+DYABD*DPREMA(N,2)+DZABD*DPREMA(N,3))*DAUKM
	RETURN
	END

	SUBROUTINE PREc(DEQ1,DEQ2,DPREMA)

C CALCULATES THE MATRIX OF GENERAL PRECESSION FROM DEQ1 TO DEQ2

	IMPLICIT REAL*8 (D)
	DIMENSION DPREMA(3,3)
	DATA DCSAR/4.848136812D-6/,DC1900/1900.D0/,DC1M2/.01D0/,
     * DC1/2304.25D0/,DC2/1.396D0/,DC3/.302D0/,DC4/.018D0/,DC5/.791D0/
     * ,DC6/2004.683D0/,DC7/-.853D0/,DC8/-.426D0/,DC9/-.042D0/
	DT0=(DEQ1-DC1900)*DC1M2
	DT=(DEQ2-DEQ1)*DC1M2
	DTS=DT*DT
	DTC=DTS*DT
	DZETA=((DC1+DC2*DT0)*DT+DC3*DTS+DC4*DTC)*DCSAR
	DZETT=DZETA+DC5*DTS*DCSAR
	DTHET=((DC6+DC7*DT0)*DT+DC8*DTS+DC9*DTC)*DCSAR
	DSZETA=DSIN(DZETA)
	DCZETA=DCOS(DZETA)
	DSZETT=DSIN(DZETT)
	DCZETT=DCOS(DZETT)
	DSTHET=DSIN(DTHET)
	DCTHET=DCOS(DTHET)
	DA=DSZETA*DSZETT
	DB=DCZETA*DSZETT
	DC=DSZETA*DCZETT
	DD=DCZETA*DCZETT
	DPREMA(1,1)= DD*DCTHET-DA
	DPREMA(1,2)=-DC*DCTHET-DB
	DPREMA(1,3)=-DSTHET*DCZETT
	DPREMA(2,1)= DB*DCTHET+DC
	DPREMA(2,2)=-DA*DCTHET+DD
	DPREMA(2,3)=-DSTHET*DSZETT
	DPREMA(3,1)= DCZETA*DSTHET
	DPREMA(3,2)=-DSZETA*DSTHET
	DPREMA(3,3)= DCTHET
	RETURN
	END

	subroutine Eq2Gal(RAepo,Depo,Epoch,gl,b)

c Converts equatorial coordinates (RAepo,Depo) given in radians 
c from any Julian epoch "Epoch" (e.g. 2001.526) into the galactic
c coordinates (gl,b) [radians].

	implicit real*8 (a-h,o-z)
	data B1950/2433282.42345905d0/,pi/3.141592653589d0/,ifirst/0/
c Standard galactic center and pole coordinates at B1950 [degrees]: 
     * , RAp,Dp,gle/192.25d0,27.40d0,33d0/

	DJepo=2451545+365.25d0*(Epoch-2000d0)
c	call PREnew(DJepo,B1950,RAepo,Depo,RA1950,D1950)
	call PREnew(RAepo,Depo,RA1950,D1950,DJepo,B1950)

	if(ifirst.ne.0) go to 1
	ifirst=ifirst+1
	pi_180=pi/180
	RApr=RAp*pi_180
	Dpr=Dp*pi_180
c The angular distance: galactic center to equator
	gl0=gle*pi_180
	sinDp=dsin(Dpr)
	cosDp=dcos(Dpr)

1	sinb=sinDp*dsin(D1950)+cosDp*dcos(D1950)*dcos(RA1950-RApr)
	b=dasin(sinb)
	CbSdl=dsin(D1950)-sinb*sinDp
	CbCdl=dcos(D1950)*dsin(RA1950-RApr)*cosDp
	gl=datan2(CbSdl,CbCdl)+gl0
	gl=dmod(gl+pi+pi,pi+pi)

	end

	SUBROUTINE PREold(dra,d,dra1,d1,Dje1,Dje2)

C CALCULATES GENERAL PRECESSION FROM Dje1 TO Dje2 (old IAU theory)

	IMPLICIT REAL*8 (D,t)
	DATA DCSAR/4.848136812D-6/,dpi/3.141592653589793d0/
     * ,DC1/2304.25D0/,DC2/1.396D0/,DC3/.302D0/,DC4/.018D0/,DC5/.791D0/
     * ,DC6/2004.683D0/,DC7/-.853D0/,DC8/-.426D0/,DC9/-.042D0/
	DT0=(Dje1-2415020d0)/36525
	DT=(Dje2-Dje1)/36525
	DTS=DT*DT
	DTC=DTS*DT
	DZETA=((DC1+DC2*DT0)*DT+DC3*DTS+DC4*DTC)*DCSAR
	DZETT=DZETA+DC5*DTS*DCSAR
	DTHET=((DC6+DC7*DT0)*DT+DC8*DTS+DC9*DTC)*DCSAR
	DSTHET=DSIN(DTHET)
	DCTHET=DCOS(DTHET)
	dra1=dzett+datan2(sin(dra+dzeta),-tan(d)*dsthet+
     + dcthet*cos(dra+dzeta))
	d1=asin(sin(d)*dcthet+cos(d)*dsthet*cos(dra+dzeta))
c correct the RA at the epoch of observations
	t=(dje2-2451545.)/36525
	dra1=dra1+(.0775+(.0851+.00002*t)*t)*dpi/(12*3600)
	if(dra1.lt.0d0) dra1=dra1+2*dpi
	END


	SUBROUTINE PREnew(dra,d,dra1,d1,Dje1,Dje2)

C CALCULATES GENERAL PRECESSION FROM Dje1 TO Dje2 (new IAU1976 theory)

	implicit real*8 (d,r)
	DATA dpi/3.141592653589793d0/
	CALL PRE(Dje1,Dje2,dzeta,dz,dth)
	dc=cos(dra+dzeta)
	dra1=dz+datan2(sin(dra+dzeta),-tan(d)*sin(dth)+cos(dth)*dc)
	d1=asin(sin(d)*cos(dth)+cos(d)*sin(dth)*dc)
	dra1=dmod(dra1+2*dpi,2*dpi)
	end

	SUBROUTINE PRE(DJE1,DJE2,dzeta,dzet,dthet)

C CALCULATES GENERAL PRECESSION FROM DJE1 TO DJE2

	IMPLICIT REAL*8 (D)
c Stale wg J.H.Lieske 1979, Astron. Astrophys. 73, 282.
	DATA DCSAR/4.848136812D-6/,J2000/2451545/,DC1/2306.2181D0/,
     * DC2/1.39656D0/,DC3/.30188D0/,DC4/.017998D0/,DC5/1.09468D0/
     * ,DC6/2004.3109D0/,DC7/-.8533D0/,DC8/-.42665D0/,DC9/-.041833D0/
	DT0=(Dje1-j2000)/36525
	DT=(Dje2-Dje1)/36525
	DTS=DT*DT
	DTC=DTS*DT
	DZETA=((DC1+(DC2-1.39d-4*dt0)*DT0)*DT+(DC3-3.44d-4*dt0)*DTS+
     * DC4*DTC)*DCSAR
	dzet =DZETA+((DC5-dc3+4.1d-4*dt0)*DTS+.000205*dtc)*DCSAR
	DTHET=((DC6+(DC7-2.17d-4*dt0)*DT0)*DT+(DC8-2.17d-4*dt0)*DTS+
     * DC9*DTC)*DCSAR
	END


	SUBROUTINE nutate(DJ,ra,d,ra1,d1)
c Poprawia rektascensje (ra) i deklinacje (d) na efekt nutacji.
c Na wyjsciu ra1 i d1 sa wspolrzednymi poprawionymi [rad].
	implicit real*8 (d,e,r)
	call nutation(dj,dp,de,e)
	dce=dcos(e)
	dse=dsin(e)
	dsd=dsin(d)
	dcd=dcos(d)
	dsa=dsin(ra)
	dsb=dce*dsd-dse*dcd*dsa
	dcb=dsqrt(1-dsb*dsb)
	dl=datan2(dse*dsd+dce*dcd*dsa,dcd*dcos(ra))+dp
	dce=dcos(e+de)
	dse=dsin(e+de)
	dsl=dsin(dl)
	d1=dasin(dce*dsb+dse*dcb*dsl)
	ra1=datan2(-dse*dsb+dce*dcb*dsl,dcb*dcos(dl))
	if(ra1.lt.0.) ra1=ra1+2.*3.141592653589793d0
	end

	subroutine nutation(dj,dpsi,deps,eps)
c oblicza nutacje w dlugosci (dpsi) i nachyleniu ekliptyki do rownika
c (deps) oraz nachylenie (eps, w radianach) na date julianska dj.
	implicit real*8 (d,e,t)
	integer*2 k,k1,k2
	integer*4 ide
	dimension da(5),k(5,106),k1(5,61),k2(5,45),ide(2,106),bd(15)
     *,be(15)
	equivalence (k(1,1),k1(1,1)),(k(1,62),k2(1,1))
	data bd/-174.2,.2,-1.6,-3.4,1.2,-.5,.1,-.1,.1,-.2,.1,-.4,0.,.1,-.1
     */,be/8.9,.5,-3.1,-.1,-.6,.3,0.,0.,0.,-.5,0.,0.,-.1,2*0./,ide/
     *-171996,92025,2062,-895,-13187,5736,1426,54,-517,224,217,-95,
     *129,-70,17,0,-16,7,-2274,977,712,-7,-386,200,-301,129,63,-33,
     *-58,32,     46,-24,11,0,-3,1,-3,0,-2,1,1,0,48,1,-22,0,-15,9,
     *-12,6,-6,3,-5,3,4,-2,4,-2,-4,0,1,0,1,0,-1,0,1,0,1,0,-1,0,
     *-158,-1,123,-53,63,-2,-59,26,-51,27,-38,16,29,-1,29,-12,-31,13,
     *26,-1,21,-10,16,-8,-13,7,-10,5,-7,0,7,-3,-7,3,-8,3,6,0,6,-3,-6,3,
     *-7,3,6,-3,-5,3,5,0,-5,3,-4,0,4,0,-4,0,-3,0,3,0,-3,1,-3,1,-2,1,
     *-3,1,-3,1,2,-1,-2,1,2,-1,-2,1,2,0,2,-1,1,-1,-1,0,1,-1,-2,1,-1,0,
     *1,-1,-1,1,-1,1,1,0,1,0,1,-1,-1,0,-1,0,1,0,1,0,-1,0,1,0,1,0,
     *-1,0,-1,0,-1,0,-1,0,-1,0,-1,0,-1,0,1,0,-1,0,1,0/
	data k1/4*0,1, 4*0,2, 0,0,2,-2,2, 0,1,4*0,1,2,-2,2 ,0,-1,2,-2,2,
     c0,0,2,-2,1, 0,2,4*0,2,2,-2,2, 0,0,2,0,2, 1,6*0,2,0,1, 1,0,2,0,2,
     c1,3*0,1,-1,3*0,1,    -2,0,2,0,1, 2,0,-2,0,0, -2,0,2,0,2, 1,-1,0,-1
     c,0,0,-2,2,-2,1, 2,0,-2,0,1, 2,0,0,-2,3*0,2,-2,0, 0,1,0,0,1,0,-1,0,
     c0,1,-2,0,0,2,1,0,-1,2,-2,1,2,0,0,-2,1,0,1,2,-2,1,1,0,0,-1,0,2,1,0,
     c-2,0,0,0,-2,2,1,0,1,-2,2,0, 0,1,0,0,2, -1,0,0,1,1, 0,1,2,-2,0,
     c1,0,0,-2,0,-1,0,2,0,2,3*0,2,0,  -1,0,3*2,1,0,2,0,1,0,0,4*2,4*0,
     c1,0,2,-2,2,2,0,2,0,2,0,0,2,0,0, -1,0,2,0,1, -1,0,0,2,1, 1,0,0,-2,1
     c, -1,0,2,2,1, 1,1,0,-2,0, 0,1,2,0,2, 0,-1,2,0,2, 1,0,3*2, 1,0,0,2,
     c0, 2,0,2,-2,2, 3*0,2,1, 0,0,2,2,1, 1,0,2,-2,1, 3*0,-2,1, 1,-1,3*0/
c62
     *, k2/2,0,2,0,1, 0,1,0,-2,0, 1,0,-2,5*0,1,0, 1,1,3*0, 1,0,2,0,0,
     c1,-1,2,0,2, 2*-1,3*2, -2,3*0,1, 3,0,2,0,2, 0,-1,3*2, 1,1,2,0,2,
     c-1,0,2,-2,1, 2,3*0,1, 1,3*0,2, 3,6*0,2,1,2, -1,3*0,2, 1,0,0,-4,0,
     c-2,0,3*2,-1,0,2,4,2, 2,0,0,-4,0, 1,1,2,-2,2, 1,0,2,2,1, -2,0,2,4,2
     c,-1,0,4,0,2, 1,-1,0,-2,0, 2,0,2,-2,1,2,0,3*2, 1,0,0,2,1, 0,0,4,-2,
     c2, 3,0,2,-2,2, 1,0,2,-2,0, 0,1,2,0,1, 2*-1,0,2,1, 0,0,-2,0,1,
     c0,0,2,-1,2, 0,1,0,2,0, 1,0,2*-2,0, 0,-1,2,0,3*1,0,-2,1, 1,0,-2,2,0
     c, 2,0,0,2,3*0,2,4,2, 0,1,0,1,0/
	df(d1,i2,d2,d3,d4)=(d1+dmod(i2*t,1d0)*360*3600+
     *t*(d2+t*(d3+t*d4)))*dpi/(3600*180)
	dpi=3.141592653589793d0
	t=(dj-2451545d0)/36525d0
	da(1)=df( 485866.733d0,1325, 715922.633d0, 31.310d0,.064d0)
	da(2)=df(1287099.804d0,  99,1292581.224d0,  -.577d0,-.012d0)
	da(3)=df( 335778.877d0,1342, 295263.137d0,-13.257d0,.011d0)
	da(4)=df(1072261.307d0,1236,1105601.328d0, -6.891d0,.019d0)
	da(5)=df( 450160.28d0,   -5,-482890.539d0,  7.455d0,.008d0)
	dpsi=0
	deps=0
	cd=0
	ce=0
	do 3 i=106,1,-1
	dfaz=0
	do 1 j=1,5
1	dfaz=dfaz+k(j,i)*da(j)
	if(i.gt.15) go to 2
	cd=t*bd(i)
	ce=t*be(i)
2	dpsi=dpsi+(ide(1,i)+cd)*dsin(dfaz)
3	deps=deps+(ide(2,i)+ce)*dcos(dfaz)
	dpsi=dpsi/(10000d0*3600*180)*dpi
	deps=deps/(10000d0*3600*180)*dpi
	eps=df(84381.448d0,0,-46.815d0,-.00059d0,.001813d0)
	end


	FUNCTION JD(L,M,N,J1G0)

c Input:  L - calendar year (years BC numbered 0, -1, -2, ...)
c         M - calendar month (for January M=1, February M=2, ..., M=12)
c         N - calendar day of the month M (1 to 28/29/30/31)
c      J1G0 - to be set to 1 for Julian and to 0 for Gregorian calendar
c Output: JD - Julian Day number
c  Calculates the Julian Day number (JD) from Gregorian or Julian
c  calendar dates. This integer number corresponds to the noon of 
c  the date (i.e. 12 hours of Universal Time).
c  The procedure was tested to be good since 1 March, -100100 (of both 
c  the calendars) up to a few millions (10**6) years into the future.
c  The algorithm is based on D.A. Hatcher, Q.Jl.R.Astron.Soc. 25(1984), 53-55
c  slightly modified by K.M. Borkowski (Post.Astron. 25(1987), 275-279).

      JD=(L+(M-8)/6+100100)*1461/4+(153*MOD(M+9,12)+2)/5+N-34840408
      IF(J1G0.LE.0)          JD = JD-(L+100100+(M-8)/6)/100*3/4+752
c     MJD=JD-2400000.5d0   ! this formula gives Modified Julian Day number
      END
	
	
