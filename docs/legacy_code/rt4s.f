
c=======================================================
c     21.09.2010  dodanie opcji -c
c     15.04.2011
c     04.05.2011  zablokowanie tworzenia plikow dla gnuplota
c                 kalibrowanie skanow z jednego dnia 
c=======================================================

	implicit none


	include 'rt4sdr_par.f'
	logical jest
	character*(*) nazwa1*20,linia*120,snam*25,head(14)*60,
     & title*20,polar*3,argument(2)*20,progname*10,path*40,copy*80,
     & name*60,ai*3,atime*6,aut*6,header(noss,14)*80,test*80,adat*6,
     & pom1*30,rt4sdir*80,caltab_dir*80,dev1*3
	character*1  opt,que,q1,q,t(8)*10,c,files_out*1,key
	integer i,n,j,k,rnc,kk,ln,opcja,iii,ind1,k1,k2,l_arg,
     & time(noss,3),ut(noss,3),dmax,dmin,dat(noss),disc(2,noss),
     & next_st_day,next_ut_day,pov,opcja2,dd,mm,yy,julday,obsep,
     & e(10000)
      integer op_c
	real sp(noss,max_ch),sfold(max_ch),ster(noss,5),factor,factor0,
     & tsys(noss),min,max,a(1000,max_ch,4),dop1(1000,max_ch),
     & dop2(1000,max_ch),f(10000),fl,fr

      REAL FIT(max_ch),SPEC(max_ch),s_f(max_ch),ACOEF(11,11),
     & SERR(11),XSCALE,XOFFSET,uppol,downpol,S0(noss,max_ch),
     & array1(noss,max_ch),array2(noss,max_ch),sc,
     & width1,sum1(max_ch),sum2(max_ch),xmax2,ymax2,sum(max_ch),
     & time2(noss),time3(noss),ut2(noss),ut3(noss),t03,ut03,t0,ut0,
     & az1,az2,el1,el2,az(noss),el(noss),dop(max_ch),
     & S01(max_ch),sump(max_ch)
       
      INTEGER KKA(20),IERR,IDEG,bch,ech,pol1,pol2,nsum1,nsum2
      integer PGOPEN,ID1,NC,ID3,ID0,ii,pol(2),KK2(20)
      REAL BW,PV,VC,FREQ
      COMMON/STEER/ NC,BW,PV,VC,FREQ      
      COMMON/DIR/ rt4sdir 	    
      COMMON/DIR_CAL/ caltab_dir    
      

c------ pliki ze sciezkami do katalogow --    
	include 'DIRNAME'    
      include 'DIRNAME_CALTAB'
c------------------------------------------


        dev1='/xs'

c	 test='export PS1="\[\e[34;40m\]\wRT4S>"'   
c       call system (test)	
	
	    
	 progname='rt4s10'   
       pol1=1
	 pol2=2
        !pol1 - numer BBC dla LHC
        !pol2 - numer BBC dla RHC 	    
	 pol(1)=pol1    
	 pol(2)=pol2   

	    
	    
	    
	    
	    
	    
c	     ID0 = PGOPEN('/xw') 
c           IF (ID0.LE.0) STOP
c           CALL PGASK(.FALSE.)
	     
	     ID1 = PGOPEN(dev1) 
           IF (ID1.LE.0) STOP
           CALL PGASK(.FALSE.)

c	      ID2 = PGOPEN('/xw') 
c            IF (ID2.LE.0) STOP
c            CALL PGASK(.FALSE.)

      l_arg=iargc()
      do i=1,l_arg
        call getarg(i,argument(i))
      enddo
	





c  sp - raw spectra

c  max_ch - maximum nubber of channels (array size declaration)

c  noss - number of sub scans	(array size declaration)

c  ster(noss,5) - 
c       ster(n,1)  NC
c       ster(n,2)  BW
c       ster(n,3)  PV
c       ster(n,4)  VC
c       ster(n,5)  FREQ0

c  ln   - line number of data input file (in case of reading errors)  

c  nazwa1 - nazwa pliku z danymi wejsciowymi	
	
c  snam  - source name	
	

c	     ID1 = PGOPEN('/xs') 
c           IF (ID1.LE.0) STOP
c           CALL PGASK(.FALSE.)


      Write(*,*)'***************************************************'
      Write(*,*)'*            Reducting Tool 4 Specta              *'
      Write(*,*)'*              ver.10  (2011.05.04)               *'      
	Write(*,*)'***************************************************'

      Write(*,*)
      Write(*,*)'RT4S >>  options:'	
      Write(*,*)'RT4S >>           -c (without Ta -> Jy calibration)'       
	 
	 
	 rnc=4096  !czytana ilosc kanalow

      op_c=0
	if (argument(1)(1:1).eq.'-') then
	   
	   if (argument(1)(2:2).eq.'c') op_c=1      
	
	endif
	
	if (argument(2)(1:1).eq.'-') then
	   
	   if (argument(2)(2:2).eq.'c') op_c=1      
	
	endif	
	

	
	
	if (l_arg.gt.0) write(*,*)'<< arg 1 =',argument(1)	
	if (l_arg.eq.2) write(*,*)'<< arg 2 =',argument(2)	
	write(*,*)'___________________________________________________'	
	
	if (op_c.eq.1) 
     & write(*,*)'> Calibration tables will not be applied'	
	
	
	
	if ((l_arg.eq.0).or.(argument(1)(1:1).eq.'-'))
     & write(*,*)'RT4S >> no input file in command line'
	
	if ((l_arg.gt.0).and.(argument(1)(1:1).ne.'-')) then
	nazwa1=argument(1)

	goto 103
	endif
	
	
99    continue
100   FORMAT('RT4S >> Data file name (slap format): ',$)	     
	WRITE(*,100)     
	read(*,*)nazwa1     
	   
103       inquire(file=nazwa1,exist=jest)
	     
     	 if (jest) then
	      goto 102
	 else
c101         FORMAT('RT4S >> plik "',*,'" nie istnieje')	 	 
c	      WRITE(*,101)nazwa1(1:index(nazwa1,' '))   
            WRITE(*,*)'RT4S >> file "'
     &,nazwa1(1:index(nazwa1,' ')),'" do not exist'


	     goto 99
	 endif
	 

102   continue

c---------------- pyta o BBC
	write(*,*)'> Works on BBC ',pol1,',',pol2
98    FORMAT('RT4S >> do you want to change BBCs? (yes=y / NO=*) ',$)      	
	write(*,98)
	read(*,*)q
97    FORMAT('RT4S >> 1 BBC=  <1:4>',$)    
96    FORMAT('RT4S >> 2 BBC=  <1:4>',$)    
95    FORMAT('RT4S >> bad value <1:4> only !')
      if ((q.eq.'Y').or.(q.eq.'y')) then
	 c='f'
	  do while (c.eq.'f') 
	  write(*,97)	  
        read(*,*)pol1 
	  if  ((pol1.eq.1).or.(pol1.eq.2).or.
     &      (pol1.eq.3).or.(pol1.eq.4)) then 
           c='t'
	   else
	   write(*,95)
	   endif
	  enddo

	 c='f'	  
	  do while (c.eq.'f') 
	  write(*,96)	  
        read(*,*)pol2 
	  if  ((pol2.eq.1).or.(pol2.eq.2).or.
     &      (pol2.eq.3).or.(pol2.eq.4)) then 
           c='t'
	   else
	   write(*,95)
	   endif
	  enddo
       endif
	 write(*,*)'> Works on BBC ',pol1,',',pol2	 
	
	 pol(1)=pol1    
	 pol(2)=pol2 
c-----------------------------------------------



      files_out='n'
130   FORMAT('RT4S >> Creating files for dynamic spectrum 
     & (yes=y / NO=*)',$)	     
	WRITE(*,130)     
	read(*,*)files_out      



112   FORMAT('RT4S >> Show each line preview?  (yes=y / NO=*)',$)	
	WRITE(*,112)	
	read(*,*)q1	
	
	 
	 
	 
	 
	     
c==================== Czyta dane wejsciowe ===================      
       open (33,file=nazwa1)

       n=0
       ln=0


800    read(33,'(a120)',end=900)linia
	    

	    ln=ln+1
	    call szukaj(linia,'???',i)	    
	    if (i.gt.0) then	    
	     read(33,*)
	     read(33,*)	    
	     read(33,*)az1,az2,el1,el2      !azymut, elewacja
                     az(n+1)=az1+(az2/60.)
                     el(n+1)=90.-(el1+(el2/60.))	    
	     read(33,*)dat(n+1)	    
	     read(33,*)time(n+1,1),time(n+1,2),time(n+1,3) !time ST	     
	     read(33,*)tsys(n+1) !T sys	     
	     
	    endif
	    
	   call szukaj(linia,'$$$',i)
	   if (i.gt.0) then
	    ln=ln+6
	    n=n+1          
	    read(33,*)ster(n,1),ster(n,2),ster(n,3),ster(n,4),ster(n,5)
     	    read(33,*)snam
	    read(33,*)!"***"
	    read(33,*)ut(n,1),ut(n,2),ut(n,3) !time UT
	    ln=ln+4

		                                                          
        
158	  format('> Subscan: ',i4,', linia ',i9.9,' | ',a10,
     &  2x,i4.4,2x,f5.2,2x,f9.7,2x,f8.3,2x,f9.3)		
	
	  Write(*,158)n,ln,snam(1:10),
     &  int(ster(n,1)),ster(n,2),ster(n,3),ster(n,4),ster(n,5)		
		
		
  
	     


200	     format(t1,f10.1,t11,f10.1,t21,f10.1,t31,f10.1,
     &      t41,f10.1,t51,f10.1,t61,f10.1,t71,f10.1)

210	     format(t1,a10,t11,a10,t21,a10,t31,a10,
     &      t41,a10,t51,a10,t61,a10,t71,a10)




	   do k=1,rnc/8
	    j=(k-1)*8

c----- zapobiega czytaniu 'zepsutych' liczb  "********"
	     read(33,210)t(1),t(2),t(3),t(4),t(5),t(6),t(7),t(8)

             do ii=1,8
		 if (t(ii)(1:1).eq.'*') then 
		     sp(n,j+ii)=0.0
		     else
		     read(t(ii),'(f10.1)')sp(n,j+ii)
		   endif
		 enddo
c----------------------------------
	ln=ln+1

      if ((q1.eq.'Y').or.(q1.eq.'y'))then	        
159		 format('linia',2x,i9.9,1x,'|',1x,8(f10.1))
		 write(*,159)ln,
     &          sp(n,j+1),sp(n,j+2),sp(n,j+3),
     &          sp(n,j+4),sp(n,j+5),sp(n,j+6),sp(n,j+7),sp(n,j+8) 
      endif

	 enddo	!k=1,rnc/8	  
	 endif    ! szukaj(linia,'$$$',i) if (i.gt.0) 

      goto 800 	     
900	rewind(33)


c---------------czyta pierwszy naglowek ----------
     	 do j=1,14
	 read(33,'(a60)')head(j)
       enddo
     	 
       rewind(33)


c---------------czyta wszystkie naglowki ----------
       do i=1,n
	  do j=1,14
	    read(33,'(a80)')header(i,j)
	  enddo
	  do j=1,(rnc/8)
	    read(33,*)
	  enddo	 
	 enddo

      close(33)

     	 write(*,*)'ilosc subscanow ',n
     
c==========================================================      



c--- zerowanie	 
	 do j=7,20
	 KKA(j)=0
	 enddo
	 
	 do j=1,max_ch
	  sum1(j)=0.
	  sum2(j)=0.	 
	 enddo
 
c------------------ zadanie wartosci parametrow	------------- 

       inquire(file='chan4cheb.txt',exist=jest)
     	 if (jest) then
        open (555,file='chan4cheb.txt')	      

	  write(*,*)'============================================'
	  write(*,*)'Kanaly do dopasowan z pliku chan4cheb.txt:'
        j=1
551     read(555,'(i4)',end=552)KKA(j)	
	  write(*,*)j,KKA(j) 
	  j=j+1
	  goto 551
552     continue	  
	  write(*,*)'============================================'	  
	  write(*,*)	 
	  close(555)
	
	 else

	 KKA(1)=10
	 KKA(2)=824
	 KKA(3)=1224
	 KKA(4)=2872
       KKA(5)=3272
	 KKA(6)=4086
	  write(*,*)'============================================'
	  write(*,*)'Plik chan4cheb.txt nie istnieje,'
	  write(*,*)'wprowadzone kanaly:'	 
       do j=1,6
	   write(*,*)j,KKA(j)
	 enddo	
	 endif !'chan4cheb.txt',exist=jest
c------------------------------------------------------------
 

c-------------- Ustala czasy obserwacji dla skanow -----------
	
	 write(adat,'(i6.6)')dat(1)
       read(adat,'(i2,i2,i2)')dd,mm,yy
	 yy=2000+yy
     
     
     
      next_st_day=0  
      next_ut_day=0  
 
      do i=1,n
	 time2(i)=real(time(i,1))+(60*time(i,2)+time(i,3))/3600.
 	 time3(i)=(3600*time(i,1))+ 60*time(i,2)+real(time(i,3))

	 ut2(i)=real(ut(i,1))+(60*ut(i,2)+ut(i,3))/3600.
 	 ut3(i)=(3600*ut(i,1))+ 60*ut(i,2)+real(ut(i,3))

c        gdy zmienia sie data ST: next_st_day=1
c        time2 czas w godzinach ST
c        time3 czas w sekubdach ST
c        gdy zmienia sie data UT: next_ut_day=1
c        ut2 czas w godzinach UT
c        ut3 czas w sekubdach UT	 
	 
	 if ((time3(i).lt.time3(i-1)).or.(next_st_day.eq.1)) then
	   next_st_day=1
 	   time3(i)=time3(i)+24.*3600.
  	   time2(i)=time2(i)+24.           
       endif
	 
	 if ((ut3(i).lt.ut3(i-1)).or.(next_ut_day.eq.1)) then
	   next_ut_day=1
 	   ut3(i)=ut3(i)+24.*3600.
  	   ut2(i)=ut2(i)+24.           
       endif
	enddo 
      
	t0=time2(1)
      t03=time3(1)
	do i=1,n
       time3(i)=time3(i)-t03	
	enddo  
 
	ut0=ut2(1)
      ut03=ut3(1)
	do i=1,n
       ut3(i)=ut3(i)-ut03	
	enddo




c------------------------------------------------------------ 
 	    



c----- wyswietla informacje o T sys --------------------------	 
	  write(*,*)'Tsys'	 
        write(*,*)'pol.| poczatek obs.   | koniec obs.     | srednia'
	  write(*,*)'LHC |',tsys(3),'|',tsys(n-1),'|',
     &(tsys(3)+tsys(n-1))/2.
	  write(*,*)'RHC |',tsys(4),'|',tsys(n),'|',
     &(tsys(4)+tsys(n))/2.	 
	  write(*,*)'===================================='
c------------------------------------------------------------

c------ ekstrakcja T sys i zapis do pliku -------
	open (888,file='tsys.dat')
	write(888,*)'# time ST | time UT | az | el | BBC1 | BBC2 | BBC3 |
     & BBC4'
	do i=1,n/4
	write(888,*)time2(4*(i-1)+1),ut2(4*(i-1)+1),az(4*(i-1)+1),
     & el(4*(i-1)+1),tsys(4*(i-1)+1),
     & tsys(4*(i-1)+2),tsys(4*(i-1)+3),tsys(4*(i-1)+4)
	enddo 
      close(888)


      

c      call system('locate '//progname//' > path')
c      open(889,file='path')
c	read(889,'(a40)')path
c	close(889)
      
c	copy='cp '//path(1:(index(path,progname(1:5)))-1)//
c     &'gplt/tsys.plot .'
c       pom1='gplt/tsys.plot .'       
c	copy='cp /home/wolak/PROGRAMY/RT4_SPEC_RED/'//pom1
      
       pom1='gplt/tsys.plot .'       






c  	 copy='cp ~/PROGRAMY/RT4_SPEC_RED/'//pom1	  

  	 copy='cp '//rt4sdir(1:index(rt4sdir,' ')-1)//pom1
	  
c  	 copy='cp /home/wolak/PROGRAMY/RT4_SPEC_RED/'//pom1
	
	write(*,*)'-->'
	write(*,*)'sent command: ',copy
	call system	(copy)
	
	write(*,*)'sent command: gnuplot tsys.plot'	
	write(*,*)'gnuplot should create file: tsys.eps'	
	call system('gnuplot tsys.plot')
	write(*,*)'-->'

c-----------------------------------------------

	    do i=1,n
	    disc(1,i)=0
          disc(2,i)=0
	    enddo


       ideg=7
	 width1=10.
       sc=0.001
       nsum1=0
	 nsum2=0

       ind1=index(snam,' ')
	 call pgslw(3)
	
c------------- polaczenia par skanow stowarzyszonych -	
	call add(sp,array1,array2,n,sc,rnc,pol1,pol2)
c-------------  

      call pgslct(ID1)
c=================== duza petla 
      do iii=1,2 !iii numer polaryzacji  1=LHC(pol1)  2=RHC(pol2)
c      call pgslct(ID1)
	opcja2=0
      i=0
40    continue
      i=i+1
     
     	    VC=  ster(8*(i-1)+1,4)
	    FREQ=ster(8*(i-1)+1,5)
	    BW=  ster(8*(i-1)+1,2)
	    NC=  int(ster(8*(i-1)+1,1))
          PV=  ster(8*(i-1)+1,3)        
	    
	    bch=1
	    ech=NC	  
	    
c	 write(*,*)'V(chan1) =',(real(i)- 1.- NC*PV)*((BW*299792.458)/
c     &  (NC*FREQ))+VC	  
	
c201    format(t6,i4,t19,f6.3,t34,f9.7,t47,f9.4,t62,f10.5)	
c         write(*,201)int(ster(8*(i-1)+1,1)),
c     &     ster(8*(i-1)+1,2),
c     &     ster(8*(i-1)+1,3),  
c     &     ster(8*(i-1)+1,4),
c     &     ster(8*(i-1)+1,5)
	   
	    
	    	    
	    if (iii.eq.1) then
	    do j=1,NC
	     SPEC(j+24)=array1(i,j)
      	 S0(i,j)=array1(i,j)
	    enddo
           title=snam(1:ind1)//' - '//'LHC'
	    endif

	    if (iii.eq.2) then
	    do j=1,NC
	     SPEC(j+24)=array2(i,j)
      	 S0(i,j)=array2(i,j)
	    enddo
           title=snam(1:ind1)//' - '//'RHC'          
	    endif






70       continue	  
c------------ umozliwia powtorne dopasowanie wielomianu
	    if (opcja.eq.2) then
	     do j=1,NC
             SPEC(j+24)=SPEC(j+24)-FIT(j)
	     enddo	     
          endif
c-------------------------------------


        call CHEB1(ACOEF,IERR,KKA,SERR,SPEC,XSCALE,XOFFSET,FIT,IDEG)    
	  call CHEB2(ACOEF,FIT,IDEG,XSCALE,XOFFSET)


	    do j=1,NC
             s_f(j)=SPEC(j+24)-FIT(j)
	    enddo
          
	    call fold(NC,BW,s_f,sfold)



c	  call  pgslct(ID1)
c	  call  pgpap(width1,1.)
	  call  pgeras


      if (iii.eq.1) then
	  call  plot3(spec,sfold,FIT,ideg,NC,
     & BW,VC,FREQ,uppol,downpol,bch,ech,SERR,sum1,nsum1,kka,
     & title,i,n,
     & time2,time3,tsys,array1,iii,pol,el,disc,opcja2) 


     
	 if ((opcja2.eq.2).and.(opcja.eq.1)) then
       
	 else

       call  read_cours(NC,uppol,downpol,
     & BW,VC,FREQ,kka,ideg,opcja,array1,spec,s0,i,bch,ech,s_f,opcja2)
       endif
	
	endif
	
      if (iii.eq.2) then
	  call  plot3(spec,sfold,FIT,ideg,NC,
     & BW,VC,FREQ,uppol,downpol,bch,ech,SERR,sum2,nsum2,kka,
     & title,i,n,
     & time2,time3,tsys,array2,iii,pol,el,disc,opcja2)
      
	 if ((opcja2.eq.2).and.(opcja.eq.1)) then
     	 else

       call  read_cours(NC,uppol,downpol,
     & BW,VC,FREQ,kka,ideg,opcja,array2,spec,s0,i,bch,ech,s_f,opcja2)
       endif
	
	
	endif	
	
	 	 
c-------- nadanie skanom i kanalom czasu i predkosci	 
	 do j=1,NC/2	 
	  a(i,j,1)=time2(8*(i-1))
	  a(i,j,2)=(real(j)-1.- NC*PV)*((BW*299792.458)/(NC*FREQ))+VC
 	
	
	 enddo	 
c--------	 
	 
	  if (iii.eq.1) then 
	 
	  if (i.eq.1) then
	    do j=1,NC/2
	     dop1(i,j)=sfold(j)
	    enddo
	  else
          call doppler_cor(dop,sfold,ster,n)	
	    do j=1,NC/2         
	     dop1(i,j)=dop(j)
	    enddo
        endif


        endif

	  if (iii.eq.2) then 
	 
	  if (i.eq.1) then
	    do j=1,NC/2
	     dop2(i,j)=sfold(j)
	    enddo
	  else
          call doppler_cor(dop,sfold,ster,n)	
	    do j=1,NC/2         
	     dop2(i,j)=dop(j)
	    enddo
        endif


        endif	 
	 
	 
	 
	 
	 
	 
	 
	 
	  if ((opcja.eq.0).or.(opcja.eq.2)) goto 70
    	 
c---------- jesli "discard"

	if (opcja2.ne.2) then
	  if (opcja.eq.10) then
	    disc(iii,i)=1
	    goto 71
	   else
	    disc(iii,i)=0
	  endif
       
	 endif

c----------	  
c-  w przypadku automatycznym	 
	if ((opcja2.eq.2).and.(disc(iii,i).eq.1)) goto 71
	 

	
	
	 
c---------- jesli "keep"
	  if ((opcja.eq.1).and.(iii.eq.1))then
	    nsum1=nsum1+1 
	    if (i.eq.1) then
	      do j=1,NC/2
	       a(i,j,3)=sfold(j) 
	       sum1(j)=sum1(j)+sfold(j)
	      enddo
	    else
	      do j=1,NC/2
	      a(i,j,3)=sfold(j)
	      enddo
	      call doppler_add(sum1,sfold,ster,n,time2,i)          
         endif
     	  endif    

	
	
	  if ((opcja.eq.1).and.(iii.eq.2))then
	    nsum2=nsum2+1 
	     if (i.eq.1) then          
	       do j=1,NC/2
	       a(i,j,4)=sfold(j)
		 sum2(j)=sum2(j)+sfold(j)
             enddo
	     else
	       do j=1,NC/2
	       a(i,j,4)=sfold(j)
             enddo
  	      call doppler_add(sum2,sfold,ster,n,time2,i)
          endif
       endif 
c----------



71	   continue 

	  if ((i+1).gt.((n/4)/2)) goto 49
        goto 40

49	 continue	
      
       

       if (iii.eq.1) then	    
	    do j=1,NC/2
	    sum1(j)=sum1(j)/real(nsum1)
          enddo	 
       endif    
 
        if (iii.eq.2) then	    
	    do j=1,NC/2
	    sum2(j)=sum2(j)/real(nsum2)
          enddo	 
       endif   
 
 

   	   


c =========     Zmiana wspolnej zmiennej po zwinieciu
          VC=  ster(1,4)
	    FREQ=ster(1,5)	
	    BW=  ster(1,2)/2.
          PV=  ster(1,3)*2.  
          NC=NC/2
	    
	    
c -------------- procedury ponownej redukcji i kalibracji na Jy	    
  	    include 'pomiary2.f'
c--------------------------------------------------------------





c     if (iii.eq.1) then	    
c      write(*,*)'Pomnozyc widmo LHC przez czynnik skalujacy (y,n)?'
c      read(*,*)q
c	 if ((q.eq.'y').or.(q.eq.'Y')) then
c	  write(*,*)'przez ile pomnozyc?'
c        read(*,*)factor	  
c	 else
c	  factor=1.0
c	 endif 
	
c	    do j=1,NC/2
c	    sum1(j)=sum1(j)*factor
c	    enddo	 
c	    call final_write(sum1,head,'LHC')
c      endif



c      if (iii.eq.2) then	    
c      write(*,*)'Pomnozyc widmo RHC przez czynnik skalujacy (y,n)?'
c      read(*,*)q
c	 if ((q.eq.'y').or.(q.eq.'Y')) then
c	  write(*,*)'przez ile pomnozyc?'
c        read(*,*)factor	  
c	 else
c	  factor=1.0
c	 endif 
c	    do j=1,NC/2
c	    sum2(j)=sum2(j)*factor
c          enddo	 
c	    call final_write(sum2,head,'RHC')
c      endif	
c	
	
	
	enddo !iii=1,2
c========================================================= 	
     

c!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
c!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
   
c przypisuje pzrametrowi PV wartosc z poczatku obserwacji 
C predkosci kanalow dla kolejnych obserwacji dopasowane sa jak w obs 1 
c!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!


	    call final_write(sum1,sum2,head,'AVR',pol1,pol2)



      if ((files_out.eq.'y').or.(files_out.eq.'Y')) then 



c================ zapis wd


c	include 'gnuplot_dynamic_files.f'

c---------------------- zapis wyrownanych w formacie slap ------
   	  pov=0
	  do i=1,n/8       
	  
	    write(atime,'(i2.2,i2.2,i2.2)')time((8*(i-1)+1),1),
     &    time((8*(i-1)+1),2),time((8*(i-1)+1),3)
	    write(aut,'(i2.2,i2.2,i2.2)')ut((8*(i-1)+1),1),
     &    ut((8*(i-1)+1),2),ut((8*(i-1)+1),3)


	  if ((disc(2,i).eq.1).or.(disc(1,i).eq.1)) then 
	  pov=pov+1
	  write(*,*)
     &'pair L-R ',i,' ST/UT',atime,'/',aut,' PASSED OVER!'
	  else
       write(*,*)
     &'pair L-R ',i,' ST/UT',atime,'/',aut,' OK'	  
	  endif
	  
	  
	  
	  
	  
	  
	  
	  if ((disc(2,i).ne.1).and.(disc(1,i).ne.1)) then
	    write(adat,'(i6.6)')dat(1)
c	    adat2(1)=adat(5:6)
c	    adat2(2)=adat(3:4)
c	    adat2(3)=adat(1:2)
	    adat=adat(5:6)//adat(3:4)//adat(1:2)
	    write(ai,'(i3.3)')i
	    name=snam(1:index(snam,' ')-1)//'_'//ai//'_'//'20'//adat//
     &    '_'//atime//'_'//aut//'.DAT'
	    call chan_write(dop1,dop2,header,name,i,fl,fr)
        endif

	  enddo

        write(*,*)' >>',pov,' pairs passed over'
        write(*,*)'>> _______________________________'
c----------------------
       
	 
	   endif
	    







     
c      call pgslct(ID2)
     
    
    
      bch=1
      ech=NC
	
      opcja2=0
 
      write(*,*)'>> press p for exit'
851   continue 
	call  pgeras      
      call  pgpage
     	
	if (opcja2.eq.1) then
	  call pgclos
	  ID3 = PGOPEN('plot.ps/cps') 
        IF (ID3.LE.0) STOP
        CALL PGASK(.FALSE.)
        call pgslct(ID3)
      endif
	
	

	call  pgsch(1.0)

         write(*,*)'nc=',NC
         write(*,*)'bw=',BW
         write(*,*)'pv=',PV


	call plot5m(sum1,sum2,bch,ech,min,max,snam,opcja2)
      if (opcja2.eq.1) goto 852

c	if (opcja2.eq.3) then 
c	  call pgswin(real(bch),real(ech),min,max)	  
c	  call parabola(sum,k1,k2,xmax2,ymax2,bch,ech,min,max) 	
c	endif 
      
	call read_cours2(max,min,opcja2,sum1,bch,ech,k1,k2)     
	
      if (opcja2.ne.98) goto 851

	
	
852	call pgclos	
	call pgend
 
      
	
 
 
 
 
   
 
 
 
 
       write(*,*)'---------KONIEC--------'
     
      end










C^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^	
c^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^



	subroutine chan_write(s1,s2,header,name,k,fl,fr)
	include 'rt4sdr_par.f'
	
	character*(*) header(noss,14)*80,name*60
	real s1(1000,max_ch),s2(1000,max_ch),r,fl,fr
      integer i,j,n,i3,k

      integer NC
      REAL BW,PV,VC,FREQ
      COMMON/STEER/ NC,BW,PV,VC,FREQ  
      
      r=1000.
	



	
c	name=head(12)(1:i1-1)//'_'//head(5)(5:8)//
c     & '20'//head(5)(9:10)//'_'//polind//'.DAT'
         
      i3=index(name,' ')
	
	open(41,file=name(1:i3-1))



	
333   format(t6,i4,t19,f6.3,t34,f9.7,t47,f9.4,t62,f11.5)	
222	format(t2,8(f10.1))	

c--------------- I --------------------

	 do i=1,10
	  write(41,'(a80)')header(8*(k-1)+1,i)
	 enddo
	 
	  write(41,333)NC,BW,PV,VC,FREQ
	 
	 do i=12,14
	  write(41,'(a80)')header(8*(k-1)+1,i)
	 enddo


	  do n=1,(NC)/8
	    j=(n-1)*8
	  write(41,222)0.5*(fl*s1(k,j+1)+fr*s2(k,j+1))*r,
     &   0.5*(fl*s1(k,j+2)+fr*s2(k,j+2))*r,
     &   0.5*(fl*s1(k,j+3)+fr*s2(k,j+3))*r,
     &   0.5*(fl*s1(k,j+4)+fr*s2(k,j+4))*r,
     &   0.5*(fl*s1(k,j+5)+fr*s2(k,j+5))*r,
     &   0.5*(fl*s1(k,j+6)+fr*s2(k,j+6))*r,
     &   0.5*(fl*s1(k,j+7)+fr*s2(k,j+7))*r,
     &   0.5*(fl*s1(k,j+8)+fr*s2(k,j+8))*r
        enddo





c--------------- V --------------------------
       
	 do i=1,10
	  write(41,'(a80)')header(8*(k-1)+1,i)
	 enddo
	 
	  write(41,333)NC,BW,PV,VC,FREQ
	 
	 do i=12,14
	  write(41,'(a80)')header(8*(k-1)+1,i)
	 enddo


	  do n=1,(NC)/8
	    j=(n-1)*8
	  write(41,222)0.5*(fr*s2(k,j+1)-fl*s1(k,j+1))*r,
     &   0.5*(fr*s2(k,j+2)-fl*s1(k,j+2))*r,
     &   0.5*(fr*s2(k,j+3)-fl*s1(k,j+3))*r,
     &   0.5*(fr*s2(k,j+4)-fl*s1(k,j+4))*r,
     &   0.5*(fr*s2(k,j+5)-fl*s1(k,j+5))*r,
     &   0.5*(fr*s2(k,j+6)-fl*s1(k,j+6))*r,
     &   0.5*(fr*s2(k,j+7)-fl*s1(k,j+7))*r,
     &   0.5*(fr*s2(k,j+8)-fl*s1(k,j+8))*r
        enddo
c--------------- LHC


	 do i=1,10
	  write(41,'(a80)')header(8*(k-1)+1,i)
	 enddo
	 
	  write(41,333)NC,BW,PV,VC,FREQ
	 
	 do i=12,14
	  write(41,'(a80)')header(8*(k-1)+1,i)
	 enddo


	  do n=1,(NC)/8
	    j=(n-1)*8
	  write(41,222)fl*s1(k,j+1)*r,fl*s1(k,j+2)*r,
     &  fl*s1(k,j+3)*r,fl*s1(k,j+4)*r,
     &  fl*s1(k,j+5)*r,fl*s1(k,j+6)*r,
     &  fl*s1(k,j+7)*r,fl*s1(k,j+8)*r
        enddo

c--------------- RHC
	
	 do i=1,10
	  write(41,'(a80)')header(8*(k-1)+1,i)
	 enddo
	 
	  write(41,333)NC,BW,PV,VC,FREQ
	 
	 do i=12,14
	  write(41,'(a80)')header(8*(k-1)+1,i)
	 enddo


	  do n=1,(NC)/8
	    j=(n-1)*8
	  write(41,222)fr*s2(k,j+1)*r,fr*s2(k,j+2)*r,
     &  fr*s2(k,j+3)*r,fr*s2(k,j+4)*r,
     &  fr*s2(k,j+5)*r,fr*s2(k,j+6)*r,
     &  fr*s2(k,j+7)*r,fr*s2(k,j+8)*r
        enddo	
	
	
c---------------	
	
	


















	close(41)
	end






		 
	 
	 
	subroutine final_write(s1,s2,head,polind,pol1,pol2)
	include 'rt4sdr_par.f'
	
	character*(*) head(14)*60,polind*3,name*60,pol*2
	real s1(max_ch),s2(max_ch),r
      integer i,j,n,i1,i3,pol1,pol2

      integer NC
      REAL BW,PV,VC,FREQ
      COMMON/STEER/ NC,BW,PV,VC,FREQ  
      
      r=1000.
	
	i1=index(head(12)(1:60),' ')

      write(pol,'(i1,i1)')pol1,pol2

	
c	name=head(12)(1:i1-1)//'_'//head(5)(5:8)//
c     & '20'//head(5)(9:10)//'_'//polind//'.DAT'


       name=head(12)(1:i1-1)//'_'//'20'//head(5)(9:10)//
     &  head(5)(7:8)//head(5)(5:6)//'_'//pol//
     &'_'//polind//'.DAT'

         
      i3=index(name,' ')
	
	open(41,file=name(1:i3-1))


c--------------- I
	
333   format(t6,i4,t19,f6.3,t34,f9.7,t47,f9.4,t62,f11.5)	
222	format(t2,8(f10.1))	

	 do i=1,10
	  write(41,'(a60)')head(i)
	 enddo
	 
	  write(41,333)NC,BW,PV,VC,FREQ
	 
	 do i=12,14
	  write(41,'(a60)')head(i)
	 enddo


	  do n=1,(NC)/8
	    j=(n-1)*8
 
      write(41,222)0.5*(s1(j+1)+s2(j+1))*r,
     &   0.5*(s1(j+2)+s2(j+2))*r,
     &   0.5*(s1(j+3)+s2(j+3))*r,
     &   0.5*(s1(j+4)+s2(j+4))*r,
     &   0.5*(s1(j+5)+s2(j+5))*r,
     &   0.5*(s1(j+6)+s2(j+6))*r,
     &   0.5*(s1(j+7)+s2(j+7))*r,
     &   0.5*(s1(j+8)+s2(j+8))*r
        enddo

c--------------- V	

	 do i=1,10
	  write(41,'(a60)')head(i)
	 enddo
	 
	  write(41,333)NC,BW,PV,VC,FREQ
	 
	 do i=12,14
	  write(41,'(a60)')head(i)
	 enddo


	  do n=1,(NC)/8
	    j=(n-1)*8
	  write(41,222)0.5*(s2(j+1)-s1(j+1))*r,
     &   0.5*(s2(j+2)-s1(j+2))*r,
     &   0.5*(s2(j+3)-s1(j+3))*r,
     &   0.5*(s2(j+4)-s1(j+4))*r,
     &   0.5*(s2(j+5)-s1(j+5))*r,
     &   0.5*(s2(j+6)-s1(j+6))*r,
     &   0.5*(s2(j+7)-s1(j+7))*r,
     &   0.5*(s2(j+8)-s1(j+8))*r

        enddo	


c--------------- LHC

	 do i=1,10
	  write(41,'(a60)')head(i)
	 enddo
	 
	  write(41,333)NC,BW,PV,VC,FREQ
	 
	 do i=12,14
	  write(41,'(a60)')head(i)
	 enddo


	  do n=1,(NC)/8
	    j=(n-1)*8
	    write(41,222)s1(j+1)*r,s1(j+2)*r,s1(j+3)*r,s1(j+4)*r,
     &	          s1(j+5)*r,s1(j+6)*r,s1(j+7)*r,s1(j+8)*r
        enddo


c--------------- RHC

	 do i=1,10
	  write(41,'(a60)')head(i)
	 enddo
	 
	  write(41,333)NC,BW,PV,VC,FREQ
	 
	 do i=12,14
	  write(41,'(a60)')head(i)
	 enddo


	  do n=1,(NC)/8
	    j=(n-1)*8
	    write(41,222)s2(j+1)*r,s2(j+2)*r,s2(j+3)*r,s2(j+4)*r,
     &	          s2(j+5)*r,s2(j+6)*r,s2(j+7)*r,s2(j+8)*r
        enddo








	close(41)
	write(*,*)'>> file ',name(1:i3-1),' CREATED'
	end
       
	 
	 
	 
	 
	 
	 
       subroutine add(sp,array1,array2,n,sc,NC,pol1,pol2)
       implicit none
	 include 'rt4sdr_par.f'
	 real sp(noss,max_ch),array1(noss,max_ch),
     &  array2(noss,max_ch),sc
       integer n,pol1,pol2,i,j,k1,k2,NC

        !pol1 - numer BBC dla LHC
        !pol2 - numer BBC dla RHC
	 
	 
	 k1=0
	 k2=0

	 do i=1,n-4

c       gdy nieparzysty skan i subskan numer pol...
        if (( mod(((i-1)/4)+1,2).ne.0).and.
     &     ((mod((i-1),4)+1).eq.pol1)) then
           k1=k1+1
	     do j=1,NC
           array1(k1,j)=(sp(i,j)-sp(i+4,j))*sc/2.0
           enddo
c	  sp(i+4) to subskan odpowiedni z parzystego (nastepnego skanu  
	  endif  

        if (( mod(((i-1)/4)+1,2).ne.0).and.
     &     ((mod((i-1),4)+1).eq.pol2)) then           
           k2=k2+1
           do j=1,NC
           array2(k2,j)=(sp(i,j)-sp(i+4,j))*sc/2.0
           enddo
  	  endif 

       enddo

      return
	end

	
	subroutine szukaj(linia,co,n)
      integer ind,n
	character *(*) linia,co
	n=0
	
	 ind=index(linia,co)
         if (ind.gt.0) then
	      n=ind+len(co)
         else 
	      n=0
	   endif
	
	
	
	return
	end
	
	



	subroutine fold(nch,b,spec,sfold)
      include 'rt4sdr_par.f'
	real b,spec(*),sfold(max_ch)
	integer nch,i,j	
	

	  do j=1,nch/2
	  sfold(j)=(spec(j)-spec(j+(nch/2)))/2.0
	  enddo


	return
	end
c==========================================================	

      
	subroutine plot3(spec,sfold,poly,ideg,nch,
     &   b,v1a,f0a,uppol,downpol,bch,ech,SERR,sum,nsum,kka,title,
     &   pair,total,time2,time3,tsys,sp,iii,pol,el,disc,opcja2) 
	include 'rt4sdr_par.f'
	real    spec(*),b,v1a,f0a,dv,sfold(max_ch),res(max_ch),
     &	  koniec,start,up,down,sp(noss,max_ch),tsys(noss),
     &        time2(noss),time3(noss),
     &        x(max_ch),y(max_ch),min,max,poly(max_ch),
     &        SERR(11),sum(*),sum0(max_ch),max_sum,rms,el(*)
	integer i,nch,n,dmin,dmax,ideg,nch1,bch,ech,nsum,kka(20),
     &        pair,total,iii,pol(2),disc(2,noss),opcja2
	
      character*(*) arms*6,asn*8,text1*14,text2*14,
     &   aserr*6,text3*12,text4*10,ascans*3,title*20,text5*20,
     &   apair*3,atotal*3
      INTEGER NC
	REAL BW,PV,VC,FREQ
      COMMON/STEER/ NC,BW,PV,VC,FREQ



	call pgsch(0.5)
	call pgslw(3)
	call pgpage
	do j=1,nch
	res(j)=spec(j+24)-poly(j)
	enddo
	
	
	
c	dv=(b*299792.458)/(f0a*1.0*nch)
c	dv=(b*299792.458)/((f0a +  b)*1.0*nch)

	do n=1,nch
	   x(n)=(real(n)- 1.- NC*PV)*((BW*299792.458)/(NC*FREQ))+VC	   
c	   x(n)=v1a+(dv*(1.0*n-1))
	   y(n)=spec(n+24)
	enddo
      
	
	
	
c--------------------residua---------------------	
	start=(bch- 1.- NC*PV)*((BW*299792.458)/(NC*FREQ))+VC	
	koniec=(ech- 1.- NC*PV)*((BW*299792.458)/(NC*FREQ))+VC

	up=6.*SERR(ideg+1)
	down=-6.*SERR(ideg+1)



	call pgsci(7)
	CALL PGSVP(0.05,0.5,0.95,0.955)	
	call pgswin(real(bch),real(ech),0.0,1.0)
	CALL PGTBOX('BSTM',0,0,' ',0.0,0)	
      call PGMTXT('t',2.,0.5,0.5,'channel')


	
	CALL PGSVP(0.05,0.5,0.85,0.95)
 	call pgsci(2)
	call pgsch(0.7)     
	call pgswin(0.,1.,0.,1.)
	write(aserr,'(f6.3)')serr(ideg+1)
	
	text3='RMS= '//aserr

      call pgslw(4)
	call pgptxt(0.02,0.85,0.0,0.,'residua')
	call pgptxt(0.02,0.05,0.0,0.,text3)	
      call pgslw(3)	

	call pgsch(0.5)
      call pgsci(7)
	
	call pgswin(start,koniec,down,up)
	  call pgbox('BA',0.0,0,'BCTSNV',0.0,0)
        call pgsci(1)
	  call pgline(nch,x,res)  
 
	




c-----------------wielomian i pierwotne widmo -----------------	

	call maksimum(poly,nch,dmax,max)
	call minimum(poly,nch,dmin,min)

c	   uppol=max+(0.25*(abs(max)+abs(min)))
c	   downpol=min-(0.25*(abs(max)+abs(min)))
	   uppol=max+5.*SERR(ideg+1)
	   downpol=min-5.*SERR(ideg+1)

	CALL PGSVP(0.05,0.5,0.55,0.85)
	call pgswin(start,koniec,downpol,uppol)
        call pgsci(7)
	  call pgbox('BA',0.0,0,'BCTSNV',0.0,0)
        call pgsci(1)
	  call pgline(nch,x,y)  
	  call pgsci(ideg+2)
	  call pgline(nch,x,poly)

	
c------------pierwotne widmo------------------------
	
	call maksimum(y,NC-10,dmax,max)
	call minimum(y,NC-10,dmin,min)
	   up=max+(0.2*(abs(max)+abs(min)))
	   down=min-(0.2*(abs(max)+abs(min)))


	CALL PGSVP(0.05,0.5,0.4,0.55)
	call pgswin(start,koniec,down,up)	




        call pgsci(7)
	  call pgbox('BA',0.0,0,'BCTSNV',0.0,0)
        call pgsci(1)
	  call pgline(nch,x,y)


cccc------ zwiniete widmo i suma -----------------

	   nch1=NC/2

	   start=(-NC*PV)*((BW*299792.458)/(NC*FREQ))+VC
	   koniec=((NC/2.)-1.-NC*PV)*((BW*299792.458)/(NC*FREQ))+VC

	    do n=1,nch1
	    x(n)=(real(n)- 1.- NC*PV)*((BW*299792.458)/(NC*FREQ))+VC
	    enddo





c	call maksimum(sfold,nch1,dmax,max)
c	call minimum(sfold,nch1,dmin,min)

c	   up=max+(0.2*(abs(max)+abs(min)))
c	   down=min-(0.2*(abs(max)+abs(min)))

c	CALL PGSVP(0.1,0.9,0.20,0.39)
c	call pgswin(start,koniec,down,up)
c        call pgsci(7)
c	  call pgbox('BSTNAC',0.0,0,'BCTSNV',0.0,0)
c        call pgsci(1)
c	  call pgline(nch1,x,sfold)  


  
	  if (nsum.ne.0) then
	    do j=1,NC/2
	  	sum0(j)=sum(j)/real(nsum)
	    enddo
	    call R_M_S(sum0,kka(1),kka(2),kka(3),(NC/2)-5,rms)	   
c--                 obciecie krancowych kanalow	   
	    call maksimum(sum0,nch1-10,dmax,max_sum)
  	    call minimum(sum0,nch1-10,dmin,min)	 
	   else
	    do j=1,NC/2
	  	sum0(j)=sum(j)
	    enddo	    
	    rms=-1. 
	    max_sum=0.  
	    min=-1.
	  endif
	




	   up=max_sum+(0.2*(abs(max_sum)+abs(min)))
	   down=min-(0.2*(abs(max_sum)+abs(min)))

	
  	  CALL PGSVP(0.05,0.5,0.20,0.39)
 	  call pgswin(start,koniec,down,up)
	  call pgbox('BSTNAC',0.0,0,'BCTSNV',0.0,0)	
        call PGMTXT('b',3.,0.5,0.5,'V\drad\u km/s')
	  
         if (nsum.ne.0) then
	    call pgslw(1)
	    call pgsci(15)
	    call pgline(nch1,x,sfold)  
          call pgsci(1)
  	    call pgslw(3)       
	   endif


	  
	  call pgslw(5)
	  call pgsci(8)
	   call pgline(nch1,x,sum0)   
        call pgsci(1) 
        call pgslw(3)

          call pgsci(3)
          call pgpt1((real(dmax)- 1.- NC*PV)
     &   *((BW*299792.458)/(NC*FREQ))+VC,max_sum,5)	
          call pgsci(1)

 	write(*,*)
400   format('> cheb ',i2.2,' fiting error =',f6.3)
c	write(*,400)ideg+1,serr(ideg+1)
401   format('> rms of added ',i4,' spectra =',f6.3) 
c 	write(*,401)nsum,rms 
402   format('> S/N =',f8.3)  	
c 	write(*,402)max_sum/rms 	
	write(*,*)'-----------------------------------' 
  
	write(arms,'(f6.3)')rms
	write(asn,'(f8.3)')max_sum/rms 	
	write(ascans,'(i3)')2*(nsum-2)+4	
	
	write(apair,'(i3)')pair	
	write(atotal,'(i3)')total/8		
	
	
	
	text1='RMS= '//arms
	text2='S/N= '//asn
	text4='+'//ascans//' scans'	
      text5='pair '//apair//' of '//atotal 

	
	
	CALL PGSVP(0.05,0.25,0.075,0.15)	
	call pgswin(0.,1.,0.,1.)	
	

	call pgsci(8) 	
	call pgsch(0.7)
       call pgsfs(2)	
	call pgrect(0.,1.,0.,1.)	
       call pgsfs(1)
	call pgslw(4)
	call pgptxt(0.08,0.7,0.0,0.,text1)  	
	call pgptxt(0.08,0.45,0.0,0.,text2)	
	call pgptxt(0.08,0.2,0.0,0.,text4)		
	call pgsch(0.5)	
	call pgsci(1)	
	call pgslw(3)
	
	
	CALL PGSVP(0.3,0.5,0.075,0.15)
	call pgswin(0.,1.,0.,1.)       
	call pgsfs(2)	
	call pgrect(0.,1.,0.,1.)
	call pgsfs(1)	
	call pgslw(4)	
	call pgsch(1.0)	
	call pgscf(3)	
	call pgptxt(0.5,0.6,0.,0.5,title)	
	call pgptxt(0.5,0.25,0.,0.5,text5)	
	call pgscf(1)	
	call pgslw(3)	
	call pgsch(0.5)	
	
      call tsys_plot(time2,time3,tsys,sp,total,pair,iii,NC,pol,el,
     & opcja2,disc)
	
	return
	end        



c--- dzialania interaktywne
	subroutine read_cours(nch,up2,down2,
     & b,v,f,k,ideg,opcja,sp,SPEC,S0,skan,bch,ech,s_f,opcja2)
	real b,v,f,XX,YY,dv,start,koniec,down2,up2
	integer k(20),kr(20),JUNK,PGCURS,nch,i,ideg,opcja,ii,skan,j,
     & bch,ech,PGBAND,opcja2
       save kr
	character*(*) ch*1, linia*80,aideg*2
     	 include 'rt4sdr_par.f'
	 real sp(noss,max_ch),SPEC(max_ch),S0(noss,max_ch),s_f(max_ch)

      INTEGER NC
	REAL BW,PV,VC,FREQ
      COMMON/STEER/ NC,BW,PV,VC,FREQ
	 
c	 dv=(b*299792.458)/((f +  b)*1.0*nch)
	
	 start=(-NC*PV)*((BW*299792.458)/(NC*FREQ))+VC	
	 koniec=(real(NC)- 1.- NC*PV)*((BW*299792.458)/(NC*FREQ))+VC	
c	 up=2.
c	 down=-2.
	 write(aideg,'(i2)')ideg
	 call option('CZEBYSZEW '//aideg//
     &' fitting option is active.',3,0.6)
       i=0
500    CALL PGSVP(0.05,0.5,0.55,0.85)
	 call pgswin(real(bch),real(ech),down2,up2)   
        JUNK= PGBAND(6, 1, 0., 0., XX, YY, CH)
c        JUNK= PGCURS(XX, YY, CH)
        IF (ICHAR(CH).EQ.0) GOTO 500      



c left mouse button = A
        if (ch.eq.'A') then
	   if (XX.gt.real(ech)) then
	      opcja=0
		goto 501  
	    else
	     i=i+1
	     k(i)=int(XX)
C	     write(*,*)'k(',i,') =',k(i)
	     call pgsci(3) !rysuje linie !
           call pgslw(8)
	     call pgsls(2)
           call pgmove(XX,down2)
	     call pgdraw(XX,up2)   
	     call pgsci(1)
           call pgslw(2)
	     call pgsls(1)
	         do j=i+1,20
	            k(j)=0
	         enddo
	   endif
	  endif
	  

c cheb poly degree set

	  if ((ch.eq.'z').or.(ch.eq.'Z')) then
	   ideg=11
	   opcja=0
	   goto 501 
	  endif
	  if (ch.eq.'1') then
	   ideg=1
	   opcja=0
	   goto 501 
	  endif	  
	  if (ch.eq.'2') then
	   ideg=2
	   opcja=0
	  goto 501 
	  endif	  
	  if (ch.eq.'3') then
	   ideg=3
	   opcja=0
	  goto 501 
	  endif	  
	  if (ch.eq.'4') then
	   ideg=4 
	   opcja=0
	   goto 501 
	  endif
	  if (ch.eq.'5') then
	   ideg=5
	   opcja=0
	   goto 501 
	  endif
	  if (ch.eq.'6') then
	   ideg=6
	   opcja=0
	   goto 501 
	  endif	  
	  if (ch.eq.'7') then
	   ideg=7
	   opcja=0
	   goto 501 
	  endif	  
	  if (ch.eq.'8') then
	   ideg=8
	   opcja=0
	   goto 501 
	  endif	  
	  if (ch.eq.'9') then
	   ideg=9
	   opcja=0
	   goto 501 
	  endif        
	  if ((ch.eq.'t').or.(ch.eq.'T')) then 
	   ideg=10
	   opcja=0
	   goto 501 
	  endif	  
	         
	  
c  keep	  
	  if ((ch.eq.'k').or.(ch.eq.'K')) then
	  opcja=1
	  goto 501 
        endif

c  discard	  
	  if ((ch.eq.'d').or.(ch.eq.'D')) then
	  opcja=10
	  goto 501 
        endif



c       ?
	  if ((ch.eq.'p').or.(ch.eq.'P')) then
	  opcja=0
	  goto 501 
	  endif

c===== powtorka dopasowania
	  if ((ch.eq.'c').or.(ch.eq.'C')) then
	  opcja=2
	  goto 501 
	  endif


c=======usuwanie z uzyciem poprzednio wybranych zakresow

	  if (((ch.eq.'x').or.(ch.eq.'X')).and.(kr(1).ne.0)) then
         do ii=1,20
	   write(*,*)ii,kr(ii)
	   
	   enddo
	   call rem(nch,sp,skan,kr,SPEC)		 
	   opcja=0
	   goto 501 
	  endif



c=======usuwanie z uzyciem poprzednio wybranych zakresow


	  if ((ch.eq.'e').or.(ch.eq.'E')) then
         
	
	   
	   call rem_auto(nch,sp,skan,kka,SPEC,s_f)
	   		 
	   opcja=0
	   goto 501 
	  endif









c===== HELP
	  if ((ch.eq.'h').or.(ch.eq.'H')) then
        include 'czeb_help.txt'	  
	  endif
c===


c======= back (przywracanie wartosci sprzed wycinania)	  
	  if ((ch.eq.'b').or.(ch.eq.'B')) then
	    do j=1,nch
	    sp(skan,j)=S0(skan,j)
	    SPEC(j+24)=sp(skan,j)
	    enddo
	   opcja=0
	   goto 501 
	  endif
c====

c===== removeing 
	  if ((ch.eq.'r').or.(ch.eq.'R')) then
	       do j=1,20
	        kr(j)=0
	       enddo
	     write(*,*)'WARNING remove option is active !'
	     call option('REMOVE option is active.',2,0.6)
	     opcja=0
	     call pgswin(real(bch),real(ech),down2,up2)               
           ii=0


c           call pgsci(2)
400        JUNK= PGBAND(6, 1, 0., 0., XX, YY, CH)        
c          JUNK= PGCURS(XX, YY, CH)
           IF (ICHAR(CH).EQ.0) GOTO 500 	  
            if (ch.eq.'A') then
 	         if (XX.gt.real(ech)) then
			opcja=0
                  call rem(nch,sp,skan,kr,SPEC)		 
		      goto 501  
 	          else
	   
	         ii=ii+1
	          kr(ii)=int(XX)
	          call pgsci(2) !rysuje linie !
                call pgslw(8)
	          call pgsls(2)
                call pgmove(XX,down2)
	          call pgdraw(XX,up2)   
	          call pgsci(1)
                call pgslw(2)
	          call pgsls(1)


	   
	           endif
	       endif
	       do j=ii+1,20
	           kr(j)=0
	       enddo
		 goto 400	  
	  
	   goto 501 
	   endif
c===

c===== magnifying  
	  if (ch.eq.'+') then
	     write(*,*)'MAGNIFY option is active'
	     call option('MAGNIFY option is active.',4,0.6)
	     opcja=0
	     call pgswin(real(bch),real(ech),down2,up2)               
           ii=0
401        JUNK= PGBAND(6, 1, 0., 0., XX, YY, CH)
c           JUNK= PGCURS(XX, YY, CH)
           IF (ICHAR(CH).EQ.0) GOTO 500 	  
            if (ch.eq.'A') then
 	         if (XX.gt.real(ech)) then
		      goto 501  
 	          else
	   
	         ii=ii+1
	          if (ii.eq.1) bch=int(XX) 
	  	    if (ii.eq.2) ech=int(XX)        
		    if (ii.gt.2) goto 501	    
		    call pgsci(4) !rysuje linie !
                call pgslw(8)
	          call pgsls(2)
                call pgmove(XX,down2)
	          call pgdraw(XX,up2)   
	          call pgsci(1)
                call pgslw(2)
	          call pgsls(1)


	   
	           endif
	       endif
		 goto 401	  
	  
	   goto 501 
	   endif
c===
c======= pomniejszanie	  
	  if (ch.eq.'-') then
         bch=1
	   ech=nch
	   opcja=0
	   goto 501 
	  endif
c====

c======= zaznaczanie total flux  
	  if ((ch.eq.'i').or.(ch.eq.'I')) then

	   call option('bad total flux points marking.',5,0.6)
	   call pgswin(real(bch),real(ech),down2,up2)	 
         opcja2=1
	   opcja=0	   
	   
	   goto 501 
	  endif
c====





	  goto 500
501     continue
	return
	end

c-----------------------------------------------------------------




	subroutine option(lll,c,f)
	character*(*) lll*40
	integer c,i 
	real f
     
 	i=index(lll,'.')	
	CALL PGSVP(0.01,0.4,0.01,0.05)
	 call pgswin(0.,1.,0.,1.)	 
	 call pgsci(0) !czyszczenie!		
       call pgsfs(1)
       call pgrect(0.0,1.0,0.0,1.0)
 	 call pgscf(2)
	 call pgsci(c)      
	 call pgsch(f) 
       
	 call pgslw(6)
	 call pgsfs(2)
       call pgrect(0.0,1.0,0.0,1.0)	 
       call pgslw(2)	 
	 
	 call pgptxt(0.5,0.4,0.,0.5,lll(1:i-1))
	 call pgsci(1)	
	 CALL PGSVP(0.05,0.5,0.55,0.85)
	return 
	end
		subroutine option2(lll,c,f)
	character*(*) lll*40
	integer c,i 
	real f
     
 	i=index(lll,'.')	
	CALL PGSVP(0.01,0.4,0.01,0.05)
	 call pgswin(0.,1.,0.,1.)	 
	 call pgsci(0) !czyszczenie!		
       call pgsfs(1)
       call pgrect(0.0,1.0,0.0,1.0)
 	 call pgscf(2)
	 call pgsci(c)      
	 call pgsch(f) 
       
	 call pgslw(6)
	 call pgsfs(2)
       call pgrect(0.0,1.0,0.0,1.0)	 
       call pgslw(2)	 
	 
	 call pgptxt(0.5,0.4,0.,0.5,lll(1:i-1))
	 call pgsci(1)	
	 CALL PGSVP(0.1,0.9,0.5,0.95)
	return 
	end

      subroutine doppler_add(sum,a,ster,ns,time2,ni)
      include 'rt4sdr_par.f'
	integer i,n,NC,ns,ni
	real sum(*),a(*),V01,dv,d,ster(noss,5),dc,dmax,dcmax
      REAL BW,PV,VC,FREQ, PV0,PVlast,f,time2(*)
      COMMON/STEER/ NC,BW,PV,VC,FREQ 	
	PV0=ster(1,3)
	PVlast=ster(ns-4,3)
	V01=(real(1)- 1.- NC*PV0)*((BW*299792.458)/(NC*FREQ))+VC	
	  d=(real(1)- 1.- NC*PV)*((BW*299792.458)/(NC*FREQ))+VC - V01   	
	 dv=(BW*299792.458)/(NC*FREQ)
	 dc=d/dv
	 dmax=abs((real(1)-1.-NC*PVlast)*((BW*299792.458)/
     & (NC*FREQ))+VC-V01) 
	 dcmax=dmax/dv 
	  
	  write(*,*)'velocity Doppler shift since first scan= ',d*1000.,
     &' m/s'
	  write(*,*)'total velocity  Doppler shift          = ',
     &dmax*1000.,' m/s'
	  write(*,*)'channel Doppler shift                  = ',dc
	  write(*,*)'int(ch shift)                          = ',int(dc)
	  write(*,*)'ST = ',time2((8*(ni-1))+1),'h'
	
	
	
	dc=abs(dc)
c--------------v 2      
	if (d.gt.0.0001) then
	do n=int(dcmax)+1,(NC/2)
 	 f=((a(n-int(dc)-1)-a(n-int(dc)))*(dc -int(dc)) )+a(n-int(dc))	 
	 sum(n)=sum(n)+f
      enddo
	endif
	
	if (d.lt.-0.0001) then
      do n=1,(NC/2)-int(dcmax)-1
       f=((a(n+int(dc)+1)-a(n+int(dc)))*(dc -int(dc)))+a(n+int(dc)) 	
 	 sum(n)=sum(n)+f	 
	enddo
	endif	


	if ((d.ge.-0.0001).and.(d.le.0.0001)) then
       write(*,*) 'v_0 = v_end'
	do n=1,(NC/2)
 	 sum(n)=sum(n) + a(n)
	enddo
	endif


c--------------	
	return
	end


      subroutine doppler_cor(dop,a,ster,ns)
      include 'rt4sdr_par.f'
	integer i,n,NC,ns
	real a(*),dop(*),V01,dv,d,ster(noss,5),dc,dmax,dcmax
      REAL BW,PV,VC,FREQ, PV0,PVlast,f
      COMMON/STEER/ NC,BW,PV,VC,FREQ 	
	PV0=ster(1,3)
	PVlast=ster(ns-4,3)
	V01=(real(1)- 1.- NC*PV0)*((BW*299792.458)/(NC*FREQ))+VC	
	  d=(real(1)- 1.- NC*PV)*((BW*299792.458)/(NC*FREQ))+VC - V01   	
	 dv=(BW*299792.458)/(NC*FREQ)
	 dc=d/dv
	 dmax=abs((real(1)-1.-NC*PVlast)*((BW*299792.458)/
     & (NC*FREQ))+VC-V01) 
	 dcmax=dmax/dv 
	  
c	  write(*,*)'Doppler shift since first scan= ',d
c	  write(*,*)'total Doppler shift           = ',dmax
	  
c	  write(*,*)'ch shift     = ',dc
c	  write(*,*)'int(ch shift)= ',int(dc)
	  
	  dc=abs(d/dv)

c--------------v 2
	 if (d.gt.0.0001) then
	 do n=int(dcmax)+1,(NC/2)
	  f=((a(n-int(dc)-1)-a(n-int(dc)))*(dc -int(dc)) )+a(n-int(dc))
 	    dop(n)=f
       enddo
	 endif
	
       if (d.lt.-0.0001) then
	 do  n=1,(NC/2)-int(dcmax)-1
	  f=( (a(n+int(dc)+1)-a(n+int(dc)))*(dc -int(dc)))+a(n+int(dc))
 	  dop(n)=f
  	 enddo
	 endif
	     
	if ((d.ge.-0.0001).and.(d.le.0.0001)) then
      do n=1,(NC/2)
 	  dop(n)= a(n)
	enddo
	endif	 
	 

	 
	 	
c--------------	
	return
	end

c&&&&&&&&&&&&&&&&&& PROCEDURY DO DOPASOWANIA WIELOMIANOW &&&&&&&&&&

	include 'rem.f'
      include 'rem3.f'
	include 'czeb_proc.f'
	include 'pomiary_subr2.f'
	include 'read_cours3.f'
      include 'julday.f'
	include 'caltab_apply.f'
